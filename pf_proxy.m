/* pf_proxy.m — Native macOS NSURLSession streaming HTTPS reverse-proxy transport.
 * Supports TLS 1.3, HTTP/2, connection pooling, and real-time chunked SSE callbacks
 * with zero third-party dependencies (links only Foundation.framework). */
#import <Foundation/Foundation.h>
#import <dispatch/dispatch.h>
#include "pf_proxy.h"

@interface PFProxyDelegate : NSObject <NSURLSessionDataDelegate>
@property (nonatomic, assign) ProxyHdrCb onHdr;
@property (nonatomic, assign) ProxyDataCb onData;
@property (nonatomic, assign) void *userCtx;
@property (nonatomic, assign) int aborted;
@property (nonatomic, assign) int failed;
@property (nonatomic, strong) dispatch_semaphore_t doneSem;
@end

@implementation PFProxyDelegate

- (void)URLSession:(NSURLSession *)session
          dataTask:(NSURLSessionDataTask *)dataTask
didReceiveResponse:(NSURLResponse *)response
 completionHandler:(void (^)(NSURLSessionResponseDisposition))completionHandler {
    (void)session; (void)dataTask;
    int status = 200;
    const char *ctype = "application/json";
    if ([response isKindOfClass:[NSHTTPURLResponse class]]) {
        NSHTTPURLResponse *hr = (NSHTTPURLResponse *)response;
        status = (int)hr.statusCode;
        NSString *ct = hr.allHeaderFields[@"Content-Type"] ?: hr.allHeaderFields[@"content-type"];
        if (ct) ctype = [ct UTF8String];
    }
    if (self.onHdr && self.onHdr(status, ctype, self.userCtx) != 0) {
        self.aborted = 1;
        completionHandler(NSURLSessionResponseCancel);
        return;
    }
    completionHandler(NSURLSessionResponseAllow);
}

- (void)URLSession:(NSURLSession *)session
          dataTask:(NSURLSessionDataTask *)dataTask
    didReceiveData:(NSData *)data {
    (void)session;
    if (self.aborted || data.length == 0) return;
    if (self.onData && self.onData((const uint8_t *)data.bytes, (size_t)data.length, self.userCtx) != 0) {
        self.aborted = 1;
        [dataTask cancel];
    }
}

- (void)URLSession:(NSURLSession *)session
              task:(NSURLSessionTask *)task
didCompleteWithError:(NSError *)error {
    (void)session; (void)task;
    if (error && !self.aborted) self.failed = 1;
    dispatch_semaphore_signal(self.doneSem);
}

@end

int pf_proxy_post(const char *url,
                  const ProxyHeader *headers, size_t nheaders,
                  const uint8_t *body, size_t body_len,
                  ProxyHdrCb on_hdr, ProxyDataCb on_data, void *ctx) {
    @autoreleasepool {
        NSString *urlStr = [NSString stringWithUTF8String:url];
        NSURL *nsurl = [NSURL URLWithString:urlStr];
        if (!nsurl) return -1;

        NSMutableURLRequest *req = [NSMutableURLRequest requestWithURL:nsurl];
        req.HTTPMethod = @"POST";
        req.timeoutInterval = 300.0;
        [req setValue:@"application/json" forHTTPHeaderField:@"Content-Type"];
        for (size_t i = 0; i < nheaders; i++) {
            if (!headers[i].name || !headers[i].val) continue;
            NSString *k = [NSString stringWithUTF8String:headers[i].name];
            NSString *v = [NSString stringWithUTF8String:headers[i].val];
            if (k && v) [req setValue:v forHTTPHeaderField:k];
        }
        if (body && body_len > 0) {
            req.HTTPBody = [NSData dataWithBytes:body length:body_len];
        }

        PFProxyDelegate *del = [[PFProxyDelegate alloc] init];
        del.onHdr = on_hdr;
        del.onData = on_data;
        del.userCtx = ctx;
        del.doneSem = dispatch_semaphore_create(0);

        NSURLSessionConfiguration *cfg = [NSURLSessionConfiguration ephemeralSessionConfiguration];
        cfg.URLCache = nil;
        cfg.requestCachePolicy = NSURLRequestReloadIgnoringLocalCacheData;
        NSOperationQueue *q = [[NSOperationQueue alloc] init];
        q.maxConcurrentOperationCount = 1;

        NSURLSession *sess = [NSURLSession sessionWithConfiguration:cfg delegate:del delegateQueue:q];
        NSURLSessionDataTask *task = [sess dataTaskWithRequest:req];
        [task resume];
        dispatch_semaphore_wait(del.doneSem, DISPATCH_TIME_FOREVER);
        [sess finishTasksAndInvalidate];
        return del.failed ? -1 : 0;
    }
}
