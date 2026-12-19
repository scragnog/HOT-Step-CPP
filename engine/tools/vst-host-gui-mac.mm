// vst-host-gui-mac.mm — macOS editor window for vst-host --gui (#464).
// One NSWindow hosting the plugin's NSView; returns when the user closes it.

#import <Cocoa/Cocoa.h>
#include "pluginterfaces/gui/iplugview.h"

using namespace Steinberg;

// Lets plugins resize their editor; the window follows the requested size.
class MacPlugFrame final : public IPlugFrame {
    NSWindow * win_;
public:
    explicit MacPlugFrame(NSWindow * w) : win_(w) {}
    tresult PLUGIN_API resizeView(IPlugView * view, ViewRect * r) override {
        if (!r || !win_) return kResultFalse;
        [win_ setContentSize:NSMakeSize(r->right - r->left, r->bottom - r->top)];
        if (view) view->onSize(r);
        return kResultOk;
    }
    tresult PLUGIN_API queryInterface(const TUID iid, void ** obj) override {
        if (FUnknownPrivate::iidEqual(iid, IPlugFrame::iid) ||
            FUnknownPrivate::iidEqual(iid, FUnknown::iid)) {
            *obj = this;
            return kResultOk;
        }
        *obj = nullptr;
        return kNoInterface;
    }
    uint32 PLUGIN_API addRef() override { return 1; }
    uint32 PLUGIN_API release() override { return 1; }
};

@interface VstHostWindowDelegate : NSObject <NSWindowDelegate> {
@public
    IPlugView * view;
    bool removed;
}
@end

@implementation VstHostWindowDelegate
- (BOOL)windowShouldClose:(NSWindow *)sender {
    // Detach while the editor's view still exists (JUCE editors crash otherwise).
    if (view && !removed) { view->removed(); removed = true; }
    return YES;
}
- (void)windowWillClose:(NSNotification *)note {
    [NSApp stop:nil];
    // stop: only takes effect after the next event; post one so run returns.
    [NSApp postEvent:[NSEvent otherEventWithType:NSEventTypeApplicationDefined
                                        location:NSZeroPoint modifierFlags:0 timestamp:0
                                    windowNumber:0 context:nil subtype:0 data1:0 data2:0]
             atStart:YES];
}
@end

// Called from cmd_gui on the main thread. Runs the Cocoa event loop until the
// window closes; the view is detached (removed()) before this returns.
bool vst_gui_mac_run(IPlugView * view, int w, int h, const char * title) {
    @autoreleasepool {
        [NSApplication sharedApplication];
        // A bare executable needs a regular policy to show a focusable window.
        [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];

        NSWindow * win = [[NSWindow alloc]
            initWithContentRect:NSMakeRect(0, 0, w, h)
                      styleMask:NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                                NSWindowStyleMaskMiniaturizable
                        backing:NSBackingStoreBuffered
                          defer:NO];
        [win setReleasedWhenClosed:NO];
        [win setTitle:[NSString stringWithUTF8String:title ? title : "HOT-Step VST3 Plugin Editor"]];
        [win center];

        static MacPlugFrame * frame = nullptr;
        delete frame;
        frame = new MacPlugFrame(win);
        view->setFrame(frame);

        if (view->attached((__bridge void *)[win contentView], kPlatformTypeNSView) != kResultOk) {
            fprintf(stderr, "[vst-host] Failed to attach plugin view\n");
            [win close];
            return false;
        }

        VstHostWindowDelegate * del = [[VstHostWindowDelegate alloc] init];
        del->view = view;
        del->removed = false;
        [win setDelegate:del];

        [win makeKeyAndOrderFront:nil];
        [NSApp activateIgnoringOtherApps:YES];
        [NSApp run];

        if (!del->removed) view->removed();
        [win setDelegate:nil];
        return true;
    }
}
