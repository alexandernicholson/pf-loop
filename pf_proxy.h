#ifndef PF_PROXY_H
#define PF_PROXY_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const char *name;
    const char *val;
} ProxyHeader;

typedef int (*ProxyHdrCb)(int status_code, const char *content_type, void *ctx);
typedef int (*ProxyDataCb)(const uint8_t *data, size_t len, void *ctx);

/* Perform a streaming HTTP/HTTPS POST via macOS NSURLSession (zero external deps).
 * Calls on_hdr once when response headers arrive, then on_data for each chunk.
 * Returns 0 on success, -1 on transport error. */
int pf_proxy_post(const char *url,
                  const ProxyHeader *headers, size_t nheaders,
                  const uint8_t *body, size_t body_len,
                  ProxyHdrCb on_hdr, ProxyDataCb on_data, void *ctx);

#ifdef __cplusplus
}
#endif

#endif /* PF_PROXY_H */
