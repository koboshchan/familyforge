#import "update_gui.h"

#include "ff_sha256.hpp"
#include <cstdio>
#include <cstdlib>
#include <unistd.h>

@implementation FFRelease
@end

namespace {
NSString *const repository = @"https://github.com/koboshchan/familyforge";
NSString *const archiveName = @"familyforge-worker-macos-arm64-metal.tar.gz";
NSString *const appName = @"FamilyForge Worker.app";
NSString *const cliName = @"familyforge_v3_native";
NSString *const markerName = @"familyforge-build.txt";

NSString *match(NSString *input, NSString *pattern) {
    auto regex = [NSRegularExpression regularExpressionWithPattern:pattern options:0 error:nil];
    auto result = [regex firstMatchInString:input options:0 range:NSMakeRange(0, input.length)];
    return result ? [input substringWithRange:[result rangeAtIndex:1]] : nil;
}

NSURLSession *session(NSTimeInterval timeout) {
    auto config = [NSURLSessionConfiguration ephemeralSessionConfiguration];
    config.timeoutIntervalForRequest = 25;
    config.timeoutIntervalForResource = timeout;
    config.HTTPAdditionalHeaders = @{@"User-Agent": @"FamilyForge-macOS", @"Cache-Control": @"no-cache"};
    return [NSURLSession sessionWithConfiguration:config];
}

bool run(NSString *executable, NSArray<NSString *> *arguments) {
    auto task = [NSTask new];
    task.executableURL = [NSURL fileURLWithPath:executable];
    task.arguments = arguments;
    task.standardOutput = [NSFileHandle fileHandleWithNullDevice];
    task.standardError = [NSFileHandle fileHandleWithNullDevice];
    if (![task launchAndReturnError:nil]) return false;
    [task waitUntilExit];
    return task.terminationStatus == 0;
}

NSString *install(FFRelease *release, NSURL *archive, NSURL *stage, NSURL *installed,
                  BOOL autostart, BOOL *keepStage) {
    auto fm = [NSFileManager defaultManager];
    auto bytes = [NSData dataWithContentsOfURL:archive options:NSDataReadingMappedIfSafe error:nil];
    if (!bytes || ff::sha256_hex(static_cast<const uint8_t *>(bytes.bytes), bytes.length) !=
                      std::string(release.digest.UTF8String)) {
        return @"The download checksum didn’t match. Try the update again.";
    }
    auto unpack = [stage URLByAppendingPathComponent:@"unpacked" isDirectory:YES];
    if (![fm createDirectoryAtURL:unpack withIntermediateDirectories:NO attributes:nil error:nil] ||
        !run(@"/usr/bin/tar", @[@"-xzf", archive.path, @"-C", unpack.path])) {
        return @"Couldn’t extract the macOS update.";
    }
    auto marker = [NSString stringWithContentsOfURL:[unpack URLByAppendingPathComponent:markerName]
                                         encoding:NSUTF8StringEncoding error:nil];
    marker = [marker stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet];
    auto expected = [NSString stringWithFormat:@"%lld %@", release.build, release.commit];
    auto incoming = [unpack URLByAppendingPathComponent:appName];
    auto plist = [NSDictionary dictionaryWithContentsOfURL:
        [incoming URLByAppendingPathComponent:@"Contents/Info.plist"]];
    auto cli = [unpack URLByAppendingPathComponent:cliName];
    if (![marker isEqual:expected] ||
        ![plist[@"CFBundleIdentifier"] isEqual:@"org.familyforge.worker"] ||
        ![plist[@"CFBundleVersion"] isEqual:[NSString stringWithFormat:@"%lld", release.build]] ||
        ![fm isExecutableFileAtPath:[incoming URLByAppendingPathComponent:
                                     @"Contents/MacOS/FamilyForge Worker"].path] ||
        ![fm isExecutableFileAtPath:cli.path] ||
        !run(@"/usr/bin/codesign", @[@"--verify", @"--strict", incoming.path, cli.path])) {
        return @"The package didn’t match the published macOS build.";
    }

    // The staging directory is beside the app so each replacement is an atomic swap.
    auto destinations = [NSMutableArray arrayWithObject:installed];
    auto sources = [NSMutableArray arrayWithObject:incoming];
    for (NSString *name in @[cliName, markerName]) {
        auto sibling = [[installed URLByDeletingLastPathComponent] URLByAppendingPathComponent:name];
        if ([fm fileExistsAtPath:sibling.path]) {
            [destinations addObject:sibling];
            [sources addObject:[unpack URLByAppendingPathComponent:name]];
        }
    }
    NSUInteger swapped = 0;
    for (; swapped < sources.count; ++swapped) {
        NSURL *source = sources[swapped];
        NSURL *destination = destinations[swapped];
        if (renamex_np(source.fileSystemRepresentation, destination.fileSystemRepresentation, RENAME_SWAP)) break;
    }

    if (swapped == sources.count) {
        auto restart = [NSTask new];
        restart.executableURL = [NSURL fileURLWithPath:@"/bin/sh"];
        NSString *script = @"while kill -0 \"$1\" 2>/dev/null; do /bin/sleep 0.2; done\n"
                            "shift\nexec /usr/bin/open -n \"$@\"";
        auto arguments = [NSMutableArray arrayWithArray:@[@"-c", script,
            @"familyforge-restart", [NSString stringWithFormat:@"%d", getpid()], installed.path,
        ]];
        if (const char *profile = std::getenv("FAMILYFORGE_GUI_PROFILE"); profile && *profile) {
            [arguments addObjectsFromArray:@[@"--env", [NSString stringWithFormat:@"FAMILYFORGE_GUI_PROFILE=%s", profile]]];
        }
        [arguments addObjectsFromArray:@[@"--args", autostart ? @"--autostart" : @"--no-autostart"]];
        restart.arguments = arguments;
        if ([restart launchAndReturnError:nil]) return nil;
    }

    while (swapped > 0) {
        --swapped;
        NSURL *source = sources[swapped];
        NSURL *destination = destinations[swapped];
        if (renamex_np(source.fileSystemRepresentation, destination.fileSystemRepresentation, RENAME_SWAP)) {
            *keepStage = YES;
        }
    }
    if (*keepStage) return [@"Couldn’t restore every file. The previous files are in " stringByAppendingString:unpack.path];
    return @"Couldn’t install and restart FamilyForge. Check that the app folder is writable.";
}
}  // namespace

void FFCheckForUpdate(void (^completion)(FFRelease *, NSString *, BOOL)) {
    auto url = [NSURL URLWithString:@"https://api.github.com/repos/koboshchan/familyforge/releases/latest"];
    auto http = session(25);
    [[http dataTaskWithURL:url completionHandler:^(NSData *data, NSURLResponse *response, NSError *networkError) {
        FFRelease *update = nil;
        NSString *error = nil;
        auto status = [(NSHTTPURLResponse *)response statusCode];
        id release = data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:nil] : nil;
        if (networkError || status != 200 || ![release isKindOfClass:NSDictionary.class] ||
            ![release[@"assets"] isKindOfClass:NSArray.class]) {
            error = @"Couldn’t check GitHub for releases. Try again.";
        } else {
            NSMutableArray<NSDictionary *> *assets = [NSMutableArray array];
            for (id item in release[@"assets"]) {
                if ([item isKindOfClass:NSDictionary.class] && [item[@"name"] isEqual:archiveName]) {
                    [assets addObject:item];
                }
            }
            if (assets.count) {
                NSString *body = [release[@"body"] isKindOfClass:NSString.class] ? release[@"body"] : @"";
                auto build = match(body, @"(?m)^FamilyForge-Build: ([0-9]+)[ \\t\\r]*$").longLongValue;
                auto commit = match(body, @"commit `([a-f0-9]{40})`");
                NSDictionary *asset = assets.firstObject;
                NSString *digest = [asset[@"digest"] isKindOfClass:NSString.class] ? asset[@"digest"] : @"";
                NSString *download = [asset[@"browser_download_url"] isKindOfClass:NSString.class]
                    ? asset[@"browser_download_url"] : @"";
                digest = match(digest, @"^sha256:([a-f0-9]{64})$");
                NSString *prefix = [repository stringByAppendingString:@"/releases/download/"];
                NSString *suffix = [NSString stringWithFormat:@"/%@", archiveName];
                NSString *tag = [download hasPrefix:prefix] ?
                    match([download substringFromIndex:prefix.length],
                          [@"^([A-Za-z0-9_.-]+)" stringByAppendingString:
                              [NSRegularExpression escapedPatternForString:suffix]]) : nil;
                if (build <= 0 || (FF_RELEASE_BUILD > 0 && build < FF_RELEASE_BUILD)) {
                    error = @"GitHub returned incomplete or older build information. Try again.";
                } else if (FF_RELEASE_BUILD > 0 && build > FF_RELEASE_BUILD) {
                    NSString *expectedURL = tag ? [NSString stringWithFormat:@"%@%@%@", prefix, tag, suffix] : nil;
                    if (assets.count != 1 || !commit || !digest || ![download isEqual:expectedURL]) {
                        error = @"The macOS release is missing its verified download information.";
                    } else {
                        update = [FFRelease new];
                        update.build = build;
                        update.commit = commit;
                        update.digest = digest;
                        update.downloadURL = [NSURL URLWithString:download];
                    }
                }
            }
        }
        [http finishTasksAndInvalidate];
        BOOL unavailable = [networkError.domain isEqualToString:NSURLErrorDomain] &&
            (networkError.code == NSURLErrorNotConnectedToInternet ||
             networkError.code == NSURLErrorCannotFindHost || networkError.code == NSURLErrorDNSLookupFailed ||
             networkError.code == NSURLErrorCannotConnectToHost || networkError.code == NSURLErrorTimedOut ||
             networkError.code == NSURLErrorNetworkConnectionLost);
        dispatch_async(dispatch_get_main_queue(), ^{ completion(update, error, unavailable); });
    }] resume];
}

void FFInstallUpdate(FFRelease *release, BOOL autostart, void (^completion)(NSString *)) {
    auto installed = NSBundle.mainBundle.bundleURL.URLByResolvingSymlinksInPath;
    auto http = session(300);
    [[http downloadTaskWithURL:release.downloadURL completionHandler:^(NSURL *file, NSURLResponse *response, NSError *networkError) {
        NSString *error = @"Couldn’t download the macOS update. Try again.";
        if (file && !networkError && [(NSHTTPURLResponse *)response statusCode] == 200) {
            auto stage = [[installed URLByDeletingLastPathComponent]
                URLByAppendingPathComponent:[@".ff-update-" stringByAppendingString:NSUUID.UUID.UUIDString]
                                isDirectory:YES];
            auto fm = [NSFileManager defaultManager];
            if ([fm createDirectoryAtURL:stage withIntermediateDirectories:NO
                              attributes:@{NSFilePosixPermissions: @0700} error:nil]) {
                BOOL keepStage = NO;
                error = install(release, file, stage, installed, autostart, &keepStage);
                if (!keepStage) [fm removeItemAtURL:stage error:nil];
            } else {
                error = @"Couldn’t write beside the app. Move FamilyForge Worker to a writable folder.";
            }
        }
        [http finishTasksAndInvalidate];
        dispatch_async(dispatch_get_main_queue(), ^{ completion(error); });
    }] resume];
}
