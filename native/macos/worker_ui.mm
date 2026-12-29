#import <AppKit/AppKit.h>
#import <Security/Security.h>
#import "update_gui.h"

#include "ff_macos_ui.hpp"
#include "ff_sha256.hpp"

#include <algorithm>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

namespace {
NSString *const defaultServer = @"https://forge.kjt.lol";
NSString *const serverKey = @"ServerURL";
NSString *const threadsKey = @"CPUThreads";

NSString *string(const std::string& value) {
    return [NSString stringWithUTF8String:value.c_str()] ?: @"";
}

std::string text(NSString *value) {
    return value ? value.UTF8String : "";
}

NSString *trim(NSString *value) {
    return [value stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet];
}

NSString *profile() {
    const char *value = std::getenv("FAMILYFORGE_GUI_PROFILE");
    if (!value || !*value) return nil;
    return [NSURL fileURLWithPath:[NSString stringWithUTF8String:value] isDirectory:YES].URLByStandardizingPath.path;
}

NSString *profileService() {
    NSString *path = profile();
    return path ? [@"org.familyforge.worker." stringByAppendingString:string(ff::sha256_hex(text(path)))]
                : @"org.familyforge.worker";
}

NSUserDefaults *preferences() {
    static NSUserDefaults *prefs = profile() ? [[NSUserDefaults alloc] initWithSuiteName:profileService()]
                                             : NSUserDefaults.standardUserDefaults;
    return prefs;
}

NSString *serverURL(NSString *input) {
    NSURLComponents *parts = [NSURLComponents componentsWithString:trim(input)];
    auto host = parts.host.lowercaseString;
    auto scheme = parts.scheme.lowercaseString;
    BOOL loopback = [@[@"localhost", @"127.0.0.1", @"[::1]", @"::1"] containsObject:host ?: @""];
    if (!host.length || parts.user || parts.password || parts.query || parts.fragment ||
        (parts.path.length && ![parts.path isEqual:@"/"]) ||
        (![scheme isEqual:@"https"] && !(loopback && [scheme isEqual:@"http"]))) return nil;
    parts.scheme = scheme;
    parts.host = host;
    parts.path = @"";
    if (([scheme isEqual:@"https"] && parts.port.intValue == 443) ||
        ([scheme isEqual:@"http"] && parts.port.intValue == 80)) parts.port = nil;
    return parts.URL.absoluteString;
}

NSDictionary *keychainQuery(NSString *server) {
    return @{(__bridge id)kSecClass: (__bridge id)kSecClassGenericPassword,
             (__bridge id)kSecAttrService: profileService(),
             (__bridge id)kSecAttrAccount: server};
}

NSString *readToken(NSString *server) {
    NSMutableDictionary *query = [keychainQuery(server) mutableCopy];
    query[(__bridge id)kSecReturnData] = @YES;
    CFTypeRef result = nullptr;
    if (SecItemCopyMatching((__bridge CFDictionaryRef)query, &result) != errSecSuccess) return nil;
    return [[NSString alloc] initWithData:CFBridgingRelease(result) encoding:NSUTF8StringEncoding];
}

OSStatus saveToken(NSString *server, NSString *token) {
    NSData *data = [token dataUsingEncoding:NSUTF8StringEncoding];
    NSMutableDictionary *query = [keychainQuery(server) mutableCopy];
    query[(__bridge id)kSecValueData] = data;
    OSStatus status = SecItemAdd((__bridge CFDictionaryRef)query, nullptr);
    if (status == errSecDuplicateItem) {
        auto value = @{(__bridge id)kSecValueData: data};
        status = SecItemUpdate((__bridge CFDictionaryRef)keychainQuery(server), (__bridge CFDictionaryRef)value);
    }
    return status;
}

OSStatus deleteToken(NSString *server) {
    OSStatus status = SecItemDelete((__bridge CFDictionaryRef)keychainQuery(server));
    return status == errSecItemNotFound ? errSecSuccess : status;
}

NSTextField *label(NSString *title, NSFont *font = nil, NSColor *color = nil) {
    auto field = [NSTextField labelWithString:title];
    field.font = font ?: [NSFont systemFontOfSize:13];
    field.textColor = color ?: NSColor.labelColor;
    return field;
}

NSTextField *heading(NSString *title) {
    return label(title, [NSFont systemFontOfSize:15 weight:NSFontWeightSemibold]);
}

NSTextField *number(NSString *value, CGFloat size = 13, NSFontWeight weight = NSFontWeightRegular) {
    return label(value, [NSFont monospacedDigitSystemFontOfSize:size weight:weight]);
}

NSStackView *stack(NSArray<NSView *> *views, NSUserInterfaceLayoutOrientation orientation, CGFloat spacing) {
    auto view = [NSStackView stackViewWithViews:views];
    view.orientation = orientation;
    view.alignment = orientation == NSUserInterfaceLayoutOrientationVertical ? NSLayoutAttributeLeading
                                                                             : NSLayoutAttributeCenterY;
    view.spacing = spacing;
    return view;
}

NSStackView *column(NSArray<NSView *> *views, CGFloat spacing = 8) {
    return stack(views, NSUserInterfaceLayoutOrientationVertical, spacing);
}

NSStackView *row(NSArray<NSView *> *views, CGFloat spacing = 8) {
    return stack(views, NSUserInterfaceLayoutOrientationHorizontal, spacing);
}

void fill(NSView *view, NSView *parent) {
    [view.widthAnchor constraintEqualToAnchor:parent.widthAnchor].active = YES;
}

NSView *spacer() {
    return [NSView new];
}

NSView *separator() {
    NSBox *box = [NSBox new];
    box.boxType = NSBoxSeparator;
    [box.heightAnchor constraintEqualToConstant:1].active = YES;
    return box;
}

NSString *length(double value) {
    return value > 0.0 ? [NSString stringWithFormat:@"%.8f", value] : @"—";
}

NSString *gap(double worker, double reference) {
    if (worker <= 0.0 || reference <= 0.0) return @"—";
    if (std::abs(worker - reference) < 1e-6) return @"Tie";
    return [NSString stringWithFormat:@"%+.4f mm", (worker - reference) * 1000.0];
}

NSString *count(long long value) {
    return [NSNumberFormatter localizedStringFromNumber:@(value) numberStyle:NSNumberFormatterDecimalStyle];
}

NSString *stageName(const std::string& stage) {
    return [string(stage) stringByReplacingOccurrencesOfString:@"_" withString:@" "].capitalizedString;
}

NSString *uptime(double seconds) {
    auto sec = static_cast<long long>(seconds);
    return [NSString stringWithFormat:@"%02lld:%02lld:%02lld", sec / 3600, (sec / 60) % 60, sec % 60];
}

NSStackView *metric(NSString *title, NSView *value) {
    return column(@[label(title, nil, NSColor.secondaryLabelColor), value], 4);
}
}  // namespace

@interface FFWorkerApp : NSObject <NSApplicationDelegate, NSWindowDelegate, NSTableViewDataSource, NSTableViewDelegate> {
    ff::MacUiAppHooks _hooks;
    std::shared_ptr<ff::WorkerTelemetry> _telemetry;
    std::function<void()> _stopSession;
    dispatch_queue_t _workerQueue;
    dispatch_source_t _interruptSignal;
    dispatch_source_t _terminateSignal;

    NSWindow *_window;
    NSTextField *_message;
    NSTextField *_serverField;
    NSSecureTextField *_tokenField;
    NSButton *_loginButton;
    NSButton *_updateButton;
    FFRelease *_release;
    NSString *_server;
    NSTimer *_timer;
    BOOL _busyUpdating;
    BOOL _deferredUpdate;
    BOOL _endingSession;
    BOOL _terminating;

    NSTextField *_score;
    NSTextField *_mainScore;
    NSTextField *_progressText;
    NSProgressIndicator *_progress;
    NSTextField *_target;
    NSTextField *_workerBest;
    NSTextField *_mainBest;
    NSTextField *_serverBest;
    NSTextField *_gapMain;
    NSTextField *_gapServer;
    NSTextField *_throughput;
    NSTextField *_jobs;
    NSTextField *_gpu;
    NSTextField *_threadCount;
    NSTextField *_status;
    NSButton *_startStop;
    NSTableView *_table;
    NSArray<NSArray<NSString *> *> *_rows;
}
- (instancetype)initWithHooks:(const ff::MacUiAppHooks&)hooks;
@end

@implementation FFWorkerApp

- (instancetype)initWithHooks:(const ff::MacUiAppHooks&)hooks {
    if ((self = [super init])) {
        _hooks = hooks;
        _workerQueue = dispatch_queue_create("org.familyforge.worker.session", DISPATCH_QUEUE_SERIAL);
    }
    return self;
}

- (void)applicationDidFinishLaunching:(NSNotification *)notification {
    (void)notification;
    _interruptSignal = [self handleSignal:SIGINT];
    _terminateSignal = [self handleSignal:SIGTERM];
    [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];
    auto appItem = [NSMenuItem new];
    auto appMenu = [NSMenu new];
    [appMenu addItemWithTitle:@"Quit FamilyForge Worker" action:@selector(terminate:) keyEquivalent:@"q"];
    appItem.submenu = appMenu;
    NSApp.mainMenu = [NSMenu new];
    [NSApp.mainMenu addItem:appItem];
    auto editItem = [NSMenuItem new];
    auto editMenu = [[NSMenu alloc] initWithTitle:@"Edit"];
    [editMenu addItemWithTitle:@"Cut" action:@selector(cut:) keyEquivalent:@"x"];
    [editMenu addItemWithTitle:@"Copy" action:@selector(copy:) keyEquivalent:@"c"];
    [editMenu addItemWithTitle:@"Paste" action:@selector(paste:) keyEquivalent:@"v"];
    [editMenu addItemWithTitle:@"Select All" action:@selector(selectAll:) keyEquivalent:@"a"];
    editItem.submenu = editMenu;
    [NSApp.mainMenu addItem:editItem];

    _window = [[NSWindow alloc] initWithContentRect:NSMakeRect(0, 0, 530, 240)
                                         styleMask:NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                                                   NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable
                                           backing:NSBackingStoreBuffered defer:NO];
    _window.title = @"FamilyForge Worker";
    _window.delegate = self;
    _window.releasedWhenClosed = NO;
    [self checkForUpdate:nil];
    [_window center];
    [_window makeKeyAndOrderFront:nil];
    [NSApp activateIgnoringOtherApps:YES];
}

- (dispatch_source_t)handleSignal:(int)number {
    std::signal(number, SIG_IGN);
    auto source = dispatch_source_create(DISPATCH_SOURCE_TYPE_SIGNAL, number, 0, dispatch_get_main_queue());
    dispatch_source_set_event_handler(source, ^{ [NSApp terminate:nil]; });
    dispatch_activate(source);
    return source;
}

- (NSButton *)button:(NSString *)title action:(SEL)action {
    return [NSButton buttonWithTitle:title target:self action:action];
}

- (void)showContent:(NSStackView *)content size:(NSSize)size minimum:(NSSize)minimum {
    NSView *root = [NSView new];
    [root addSubview:content];
    content.translatesAutoresizingMaskIntoConstraints = NO;
    [NSLayoutConstraint activateConstraints:@[
        [content.leadingAnchor constraintEqualToAnchor:root.leadingAnchor constant:24],
        [content.trailingAnchor constraintEqualToAnchor:root.trailingAnchor constant:-24],
        [content.topAnchor constraintEqualToAnchor:root.topAnchor constant:20],
        [content.bottomAnchor constraintEqualToAnchor:root.bottomAnchor constant:-20]
    ]];
    _window.contentMinSize = minimum;
    [_window setContentSize:size];
    _window.contentView = root;
    [_window center];
}

- (void)showUpdatePage:(NSString *)title message:(NSString *)message buttons:(NSArray<NSView *> *)buttons {
    _message = [NSTextField wrappingLabelWithString:message];
    [NSLayoutConstraint activateConstraints:@[[_message.widthAnchor constraintEqualToConstant:460]]];
    auto actions = row([@[spacer()] arrayByAddingObjectsFromArray:buttons]);
    auto body = column(@[heading(title), _message, spacer(), actions], 12);
    fill(actions, body);
    [self showContent:body size:NSMakeSize(510, 178) minimum:NSMakeSize(510, 178)];
}

- (void)checkForUpdate:(id)sender {
    (void)sender;
    [self showUpdatePage:@"Checking for updates…" message:@"Contacting GitHub Releases." buttons:@[]];
    FFCheckForUpdate(^(FFRelease *release, NSString *error, BOOL unavailable) {
        if (self->_terminating) return;
        self->_deferredUpdate = unavailable && FF_RELEASE_BUILD > 0;
        if (error && FF_RELEASE_BUILD > 0 && !self->_deferredUpdate) {
            auto retry = [self button:@"Retry" action:@selector(checkForUpdate:)];
            retry.keyEquivalent = @"\r";
            [self showUpdatePage:@"Update check required" message:error
                         buttons:@[[self button:@"Quit" action:@selector(quit:)], retry]];
        } else if (release) {
            self->_release = release;
            self->_updateButton = [self button:@"Update" action:@selector(update:)];
            self->_updateButton.keyEquivalent = @"\r";
            NSString *message = [NSString stringWithFormat:
                @"Build %lld is available. FamilyForge will verify the download, install it, and restart.",
                release.build];
            [self showUpdatePage:@"FamilyForge update required" message:message
                         buttons:@[[self button:@"Quit" action:@selector(quit:)], self->_updateButton]];
        } else {
            [self beginLogin];
        }
    });
}

- (void)update:(id)sender {
    (void)sender;
    _busyUpdating = YES;
    _updateButton.enabled = NO;
    _message.stringValue = @"Downloading and verifying the macOS update…";
    FFInstallUpdate(_release, _hooks.autostart, ^(NSString *error) {
        self->_busyUpdating = NO;
        if (!error) {
            [NSApp terminate:nil];
            return;
        }
        self->_message.stringValue = error;
        self->_updateButton.title = @"Retry Check";
        self->_updateButton.action = @selector(checkForUpdate:);
        self->_updateButton.enabled = YES;
    });
}

- (void)beginLogin {
    _server = serverURL(string(_hooks.server_url));
    [self showLogin:string(_hooks.server_url) message:@""];
    if (!_server) return;
    if (_hooks.clear_saved_token && deleteToken(_server) != errSecSuccess) {
        _message.stringValue = @"Couldn’t remove the saved Keychain token.";
        return;
    }
    NSString *token = trim(string(_hooks.initial_token));
    _hooks.initial_token.clear();
    if (token.length) {
        [self verifyServer:_server token:token fromKeychain:NO];
    } else if (!_hooks.clear_saved_token) {
        [self useSavedToken];
    }
}

- (void)useSavedToken {
    NSString *server = serverURL(_serverField.stringValue);
    if (!server) {
        _message.stringValue = @"Enter an HTTPS server URL.";
        return;
    }
    _message.stringValue = @"Reading Keychain…";
    [self setLoginEnabled:NO];
    dispatch_async(_workerQueue, ^{
        NSString *token = readToken(server);
        dispatch_async(dispatch_get_main_queue(), ^{
            if (self->_terminating) return;
            if (token.length) {
                [self verifyServer:server token:token fromKeychain:YES];
            } else {
                [self setLoginEnabled:YES];
                self->_message.stringValue = @"Enter your worker token to sign in.";
            }
        });
    });
}

- (void)showLogin:(NSString *)server message:(NSString *)message {
    _serverField = [NSTextField textFieldWithString:server];
    _serverField.placeholderString = defaultServer;
    [_serverField setAccessibilityLabel:@"Server URL"];
    _tokenField = [[NSSecureTextField alloc] initWithFrame:NSZeroRect];
    _tokenField.placeholderString = @"Worker token";
    [_tokenField setAccessibilityLabel:@"Worker token"];
    _message = [NSTextField wrappingLabelWithString:message];
    _message.textColor = NSColor.secondaryLabelColor;
    _loginButton = [self button:@"Sign In" action:@selector(signIn:)];
    _loginButton.keyEquivalent = @"\r";

    auto form = [NSGridView gridViewWithViews:@[
        @[label(@"Server URL"), _serverField],
        @[label(@"Worker token"), _tokenField]
    ]];
    form.columnSpacing = 14;
    form.rowSpacing = 12;
    [form columnAtIndex:0].xPlacement = NSGridCellPlacementTrailing;
    [form columnAtIndex:1].xPlacement = NSGridCellPlacementFill;
    [form rowAtIndex:0].yPlacement = NSGridCellPlacementCenter;
    [form rowAtIndex:1].yPlacement = NSGridCellPlacementCenter;
    [_tokenField.widthAnchor constraintGreaterThanOrEqualToConstant:300].active = YES;
    auto actions = row(@[spacer(), _loginButton]);
    auto body = column(@[heading(@"Sign in to FamilyForge"), form, _message, spacer(), actions], 14);
    fill(form, body);
    fill(_message, body);
    fill(actions, body);
    [self showContent:body size:NSMakeSize(530, 222) minimum:NSMakeSize(490, 222)];
    [_window makeFirstResponder:_tokenField];
}

- (void)setLoginEnabled:(BOOL)enabled {
    _serverField.enabled = enabled;
    _tokenField.enabled = enabled;
    _loginButton.enabled = enabled;
}

- (void)signIn:(id)sender {
    (void)sender;
    NSString *server = serverURL(_serverField.stringValue);
    NSString *token = trim(_tokenField.stringValue);
    if (!server) {
        _message.stringValue = @"Enter an HTTPS server URL.";
    } else if (!token.length) {
        [self useSavedToken];
    } else {
        [self verifyServer:server token:token fromKeychain:NO];
    }
}

- (void)verifyServer:(NSString *)server token:(NSString *)token fromKeychain:(BOOL)saved {
    [self setLoginEnabled:NO];
    _message.stringValue = @"Connecting to FamilyForge…";
    dispatch_async(_workerQueue, ^{
        ff::JsonValue stats;
        std::string error = self->_hooks.verify_token(text(server), text(token), &stats);
        if (error.empty() && self->_deferredUpdate && !stats["offline_start"].as_bool())
            error = "Update check unavailable. Reconnect and reopen FamilyForge.";
        OSStatus keychainStatus = errSecSuccess;
        if (error.empty() && !saved) keychainStatus = saveToken(server, token);
        if (saved && error.find("(401 Unauthorized)") != std::string::npos) deleteToken(server);
        dispatch_async(dispatch_get_main_queue(), ^{
            if (self->_terminating) return;
            if (!error.empty()) {
                self->_message.stringValue = string(error);
                [self setLoginEnabled:YES];
                return;
            }
            if (keychainStatus != errSecSuccess) {
                self->_message.stringValue = @"Couldn’t save the worker token in Keychain. Unlock Keychain and try again.";
                [self setLoginEnabled:YES];
                return;
            }
            self->_server = server;
            self->_tokenField.stringValue = @"";
            [preferences() setObject:server forKey:serverKey];
            [self openSessionWithToken:token stats:stats];
        });
    });
}

- (void)openSessionWithToken:(NSString *)token stats:(const ff::JsonValue&)stats {
    auto telemetry = std::make_shared<ff::WorkerTelemetry>();
    telemetry->configure_hardware(_hooks.cpu_threads, _hooks.max_cpu_threads, _hooks.role_label,
                                  _hooks.has_gpu, _hooks.gpu_device_id, _hooks.initial_main_score);
    telemetry->initialize_session(stats, _deferredUpdate);
    telemetry->set_paused(!_hooks.autostart);
    _telemetry = telemetry;
    [self showDashboard];
    NSString *server = _server;
    dispatch_async(_workerQueue, ^{
        if (telemetry->quit_requested() || telemetry->logout_requested()) return;
        try {
            self->_stopSession = self->_hooks.start_worker_session(text(server), text(token), telemetry);
        } catch (...) {
            dispatch_async(dispatch_get_main_queue(), ^{
                if (self->_endingSession || self->_terminating) return;
                [self->_timer invalidate];
                self->_telemetry.reset();
                [self showLogin:server message:@"Couldn’t start the worker session. Try signing in again."];
            });
        }
    });
}

- (void)showDashboard {
    _score = number(@"—", 32, NSFontWeightSemibold);
    _mainScore = label(@"", nil, NSColor.secondaryLabelColor);
    _progressText = label(@"", nil, NSColor.secondaryLabelColor);
    _progress = [NSProgressIndicator new];
    _progress.indeterminate = NO;
    _progress.minValue = 0;
    _progress.maxValue = 100;
    [_progress setAccessibilityLabel:@"Sweep progress"];

    auto score = column(@[heading(@"Overall score"), _score, _mainScore], 4);
    auto sweep = column(@[heading(@"Sweep progress"), _progress, _progressText], 8);
    fill(_progress, sweep);
    [sweep.widthAnchor constraintGreaterThanOrEqualToConstant:225].active = YES;
    auto overview = row(@[score, spacer(), sweep], 24);
    overview.alignment = NSLayoutAttributeTop;

    _target = number(@"—", 16, NSFontWeightMedium);
    _workerBest = number(@"—");
    _mainBest = number(@"—");
    _serverBest = number(@"—");
    _gapMain = number(@"—");
    _gapServer = number(@"—");
    auto targetMetrics = row(@[metric(@"Worker best L", _workerBest), metric(@"Main best L", _mainBest),
        metric(@"Server best L", _serverBest), metric(@"Gap vs Main", _gapMain),
        metric(@"Gap vs Server Best", _gapServer)], 8);
    targetMetrics.distribution = NSStackViewDistributionEqualSpacing;
    auto target = column(@[heading(@"Current target"), _target, targetMetrics], 8);
    fill(targetMetrics, target);

    _throughput = number(@"—");
    _jobs = number(@"—");
    _gpu = number(@"—");
    _threadCount = number(@"—");
    auto slider = [NSSlider sliderWithValue:_hooks.cpu_threads minValue:1 maxValue:_hooks.max_cpu_threads
                                      target:self action:@selector(changeCPUThreads:)];
    slider.continuous = YES;
    slider.enabled = _hooks.cpu_slider_enabled && _hooks.max_cpu_threads > 1;
    [slider setAccessibilityLabel:@"CPU threads"];
    [slider.widthAnchor constraintEqualToConstant:120].active = YES;
    auto hardware = row(@[metric(@"Throughput", _throughput), metric(@"Jobs completed", _jobs),
        metric(@"Metal GPU", _gpu), metric(@"CPU threads", row(@[slider, _threadCount]))], 8);
    hardware.distribution = NSStackViewDistributionEqualSpacing;
    auto worker = column(@[heading(@"Worker statistics"), hardware]);
    fill(hardware, worker);

    _table = [NSTableView new];
    _table.dataSource = self;
    _table.delegate = self;
    _table.usesAlternatingRowBackgroundColors = YES;
    _table.columnAutoresizingStyle = NSTableViewUniformColumnAutoresizingStyle;
    _table.rowHeight = 24;
    NSArray *titles = @[@"Target", @"Stage", @"Status", @"Best L", @"Main L", @"Gap vs Main"];
    NSArray *widths = @[@60, @150, @75, @105, @105, @105];
    for (NSUInteger i = 0; i < titles.count; ++i) {
        auto tableColumn = [[NSTableColumn alloc] initWithIdentifier:[@(i) stringValue]];
        tableColumn.title = titles[i];
        tableColumn.width = [widths[i] doubleValue];
        tableColumn.minWidth = i == 1 ? 128 : 55;
        [_table addTableColumn:tableColumn];
    }
    auto scroll = [NSScrollView new];
    scroll.documentView = _table;
    scroll.hasVerticalScroller = YES;
    scroll.borderType = NSBezelBorder;
    [scroll.heightAnchor constraintGreaterThanOrEqualToConstant:152].active = YES;

    auto connection = label([NSString stringWithFormat:@"%@  ·  %@", _server, string(_hooks.role_label).capitalizedString],
                            nil, NSColor.secondaryLabelColor);
    connection.lineBreakMode = NSLineBreakByTruncatingTail;
    [connection setContentCompressionResistancePriority:NSLayoutPriorityDefaultLow
                                         forOrientation:NSLayoutConstraintOrientationHorizontal];
    auto header = row(@[label(@"FamilyForge Worker", [NSFont systemFontOfSize:19 weight:NSFontWeightSemibold]),
                        spacer(), connection]);
    _status = label(@"", nil, NSColor.secondaryLabelColor);
    _startStop = [self button:@"Start" action:@selector(startStop:)];
    _startStop.keyEquivalent = @"\r";
    [_startStop.widthAnchor constraintGreaterThanOrEqualToConstant:82].active = YES;
    auto actions = row(@[_status, spacer(), [self button:@"Log Out" action:@selector(logOut:)], _startStop]);
    auto divider1 = separator();
    auto divider2 = separator();
    auto divider3 = separator();
    auto body = column(@[header, divider1, overview, divider2, target, divider3, worker,
                         heading(@"Recent targets"), scroll, actions], 12);
    for (NSView *view in @[header, divider1, overview, divider2, target, divider3, worker, scroll, actions]) fill(view, body);
    [self showContent:body size:NSMakeSize(830, 655) minimum:NSMakeSize(775, 575)];
    [self refresh:nil];
    _timer = [NSTimer timerWithTimeInterval:0.5 target:self selector:@selector(refresh:) userInfo:nil repeats:YES];
    [NSRunLoop.mainRunLoop addTimer:_timer forMode:NSRunLoopCommonModes];
}

- (void)refresh:(NSTimer *)timer {
    (void)timer;
    if (!_telemetry || _endingSession) return;
    if (_telemetry->update_requested()) {
        if (_deferredUpdate) {
            _hooks.autostart = !_telemetry->is_paused();
            _hooks.server_url = text(_server);
            _hooks.clear_saved_token = false;
        }
        _telemetry->request_quit();
        _endingSession = YES;
        _startStop.enabled = NO;
        [self drainSession];
        return;
    }
    auto s = _telemetry->snapshot();
    _score.stringValue = length(s.current_score);
    _mainScore.stringValue = [NSString stringWithFormat:@"Main %@   ·   %d wins, %d ties",
                                 length(s.main_score), s.wins_count, s.ties_count];
    double pct = s.total_targets > 0 ? 100.0 * s.evaluated_targets / s.total_targets : 0.0;
    _progress.doubleValue = std::clamp(pct, 0.0, 100.0);
    _progressText.stringValue = [NSString stringWithFormat:@"%@ / %@ evaluated (%.1f%%)",
                                 count(s.evaluated_targets), count(s.total_targets), pct];
    if (s.link == ff::WorkerLink::Offline || s.link == ff::WorkerLink::Waiting ||
        s.link == ff::WorkerLink::Syncing || s.link == ff::WorkerLink::SyncError) {
        _target.stringValue = string(ff::worker_link_label(s.link));
    } else if (s.active_n > 0) {
        _target.stringValue = [NSString stringWithFormat:@"n = %d   ·   %@", s.active_n,
                               s.paused ? @"Paused" : stageName(s.active_stage)];
    } else {
        _target.stringValue = s.paused ? @"Ready to start" : @"Waiting for a job lease…";
    }
    _workerBest.stringValue = length(s.active_worker_L);
    _mainBest.stringValue = length(s.active_main_L);
    _serverBest.stringValue = length(s.active_server_L);
    _gapMain.stringValue = gap(s.active_worker_L, s.active_main_L);
    _gapServer.stringValue = gap(s.active_worker_L, s.active_server_L);

    _throughput.stringValue = [NSString stringWithFormat:@"%@ layouts/s", count(std::llround(s.throughput_per_sec))];
    _jobs.stringValue = count(s.jobs_done);
    _threadCount.stringValue = _hooks.cpu_slider_enabled ?
        [NSString stringWithFormat:@"%d / %d", s.cpu_threads, s.max_cpu_threads] : @"GPU only";
    if (s.has_gpu) {
        const auto gpu = ff::sample_metal_usage();
        NSString *activity = [NSString stringWithFormat:@"%d%%", gpu.busy_percent];
        if (!gpu.busy_percent && gpu.command_in_flight) activity = @"Active";
        _gpu.stringValue = [NSString stringWithFormat:@"%@ · %.2f GB", activity, gpu.allocated_bytes / 1e9];
        _gpu.toolTip = @"Worker Metal command-buffer time over the last 3 seconds and Metal memory allocated by this process.";
    } else {
        _gpu.stringValue = @"CPU only";
    }
    auto next = [NSMutableArray array];
    for (size_t i = 0; i < std::min<size_t>(16, s.recent.size()); ++i) {
        const auto& item = s.recent[i];
        [next addObject:@[[NSString stringWithFormat:@"n = %d", item.n], stageName(item.stage),
                         item.running ? (s.paused ? @"Paused" : @"Running") : @"Done",
                         length(item.worker_best_L), length(item.main_best_L),
                         gap(item.worker_best_L, item.main_best_L)]];
    }
    if (![_rows isEqualToArray:next]) {
        _rows = next;
        [_table reloadData];
    }
    NSString *state = s.paused ? @"Stopped" : @"Running";
    _status.stringValue = [NSString stringWithFormat:@"%@   ·   %@   ·   Uptime %@", state,
                           string(ff::worker_link_label(s.link)), uptime(s.uptime_sec)];
    _startStop.title = s.paused ? @"Start" : @"Stop";
}

- (NSInteger)numberOfRowsInTableView:(NSTableView *)tableView {
    (void)tableView;
    return _rows.count;
}

- (NSView *)tableView:(NSTableView *)tableView viewForTableColumn:(NSTableColumn *)tableColumn row:(NSInteger)index {
    (void)tableView;
    auto col = tableColumn.identifier.integerValue;
    return (col == 0 || col >= 3) ? number(_rows[index][col], 12) : label(_rows[index][col]);
}

- (void)changeCPUThreads:(NSSlider *)sender {
    if (!_telemetry) return;
    _hooks.cpu_threads = static_cast<int>(std::lround(sender.doubleValue));
    sender.integerValue = _hooks.cpu_threads;
    _telemetry->set_target_cpu_threads(_hooks.cpu_threads);
    [preferences() setInteger:_hooks.cpu_threads forKey:threadsKey];
    [self refresh:nil];
}

- (void)startStop:(id)sender {
    (void)sender;
    if (!_telemetry || _endingSession) return;
    _telemetry->set_paused(!_telemetry->is_paused());
    [self refresh:nil];
}

- (void)logOut:(NSButton *)sender {
    if (_endingSession) return;
    if (deleteToken(_server) != errSecSuccess) {
        auto alert = [NSAlert new];
        alert.messageText = @"Couldn’t remove the saved Keychain token.";
        [alert beginSheetModalForWindow:_window completionHandler:nil];
        return;
    }
    _endingSession = YES;
    _status.stringValue = @"Stopping worker…";
    _startStop.enabled = NO;
    sender.enabled = NO;
    _telemetry->request_logout();
    [self drainSession];
}

- (void)drainSession {
    [_timer invalidate];
    dispatch_async(_workerQueue, ^{
        if (self->_stopSession) {
            self->_stopSession();
            self->_stopSession = {};
        }
        dispatch_async(dispatch_get_main_queue(), ^{
            bool update = self->_telemetry && self->_telemetry->update_requested();
            self->_telemetry.reset();
            self->_endingSession = NO;
            if (self->_terminating) {
                [NSApp replyToApplicationShouldTerminate:YES];
            } else if (update) {
                [self checkForUpdate:nil];
            } else {
                [self showLogin:self->_server message:@""];
            }
        });
    });
}

- (void)quit:(id)sender {
    (void)sender;
    [NSApp terminate:nil];
}

- (BOOL)windowShouldClose:(NSWindow *)sender {
    (void)sender;
    [NSApp terminate:nil];
    return NO;
}

- (NSApplicationTerminateReply)applicationShouldTerminate:(NSApplication *)sender {
    (void)sender;
    if (_busyUpdating) return NSTerminateCancel;
    if (!_telemetry) {
        _terminating = YES;
        return NSTerminateNow;
    }
    _terminating = YES;
    _status.stringValue = @"Stopping worker…";
    _startStop.enabled = NO;
    _telemetry->request_quit();
    if (!_endingSession) {
        _endingSession = YES;
        [self drainSession];
    }
    return NSTerminateLater;
}
@end

namespace ff {
std::string mac_gui_saved_server() {
    @autoreleasepool {
        return text([preferences() stringForKey:serverKey] ?: defaultServer);
    }
}

int mac_gui_saved_cpu_threads() {
    @autoreleasepool {
        auto prefs = preferences();
        return [prefs objectForKey:threadsKey] ? static_cast<int>([prefs integerForKey:threadsKey]) : -1;
    }
}

std::filesystem::path mac_gui_data_dir() {
    @autoreleasepool {
        if (NSString *path = profile()) return text(path);
        NSURL *support = [NSFileManager.defaultManager URLsForDirectory:NSApplicationSupportDirectory
                                                              inDomains:NSUserDomainMask].firstObject;
        return std::filesystem::path(text(support.path)) / "FamilyForge Worker";
    }
}

int run_macos_worker_ui(const MacUiAppHooks& hooks) {
    @autoreleasepool {
        auto dir = mac_gui_data_dir();
        std::filesystem::create_directories(dir);
        int lock = open((dir / "worker.lock").c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0600);
        if (lock < 0) return 2;
        if (flock(lock, LOCK_EX | LOCK_NB) != 0) {
            close(lock);
            for (NSRunningApplication *app in [NSRunningApplication
                     runningApplicationsWithBundleIdentifier:NSBundle.mainBundle.bundleIdentifier]) {
                if (app.processIdentifier != getpid()) [app activateWithOptions:0];
            }
            return 0;
        }
        auto app = NSApplication.sharedApplication;
        FFWorkerApp *delegate = [[FFWorkerApp alloc] initWithHooks:hooks];
        app.delegate = delegate;
        [app run];
        app.delegate = nil;
        close(lock);
        return 0;
    }
}
}  // namespace ff
