#include "vcx.h"

static const char *vcx_version_str = "VideoCodex 0.1.0";

const char *vcx_version_string(void)
{
    return vcx_version_str;
}

const char *vcx_error_string(vcx_error err)
{
    switch (err) {
    case VCX_OK:                return "success";
    case VCX_ERR_INVALID_PARAM: return "invalid parameter";
    case VCX_ERR_ALLOC:         return "memory allocation failed";
    case VCX_ERR_UNSUPPORTED:   return "unsupported feature";
    case VCX_ERR_BITSTREAM:     return "bitstream error";
    case VCX_ERR_INTERNAL:      return "internal error";
    default:                    return "unknown error";
    }
}
