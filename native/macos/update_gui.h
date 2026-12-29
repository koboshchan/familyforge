#import <Foundation/Foundation.h>

@interface FFRelease : NSObject
@property(nonatomic) long long build;
@property(nonatomic, copy) NSString *commit;
@property(nonatomic, copy) NSString *digest;
@property(nonatomic, strong) NSURL *downloadURL;
@end

void FFCheckForUpdate(void (^completion)(FFRelease *release, NSString *error, BOOL unavailable));
void FFInstallUpdate(FFRelease *release, BOOL autostart, void (^completion)(NSString *error));
