#include "videocodex/vcx_internal.h"
#include <stdio.h>
#include <string.h>

int main(void) {
    uint8_t bitstream[256];
    vcx_cabac_ctx enc;
    uint8_t state = 64;
    
    memset(bitstream, 0, sizeof(bitstream));
    vcx_cabac_init(&enc, bitstream, sizeof(bitstream));
    
    printf("After init: low=%u range=%u bits_left=%d\n", 
           enc.low, enc.range, enc.bits_left);
    
    /* Encode a single 0 bin */
    vcx_cabac_encode_bin(&enc, 0, &state);
    printf("After encode 0: low=%u range=%u bits_left=%d state=%d\n",
           enc.low, enc.range, enc.bits_left, state);
    
    /* Finish */
    vcx_cabac_finish(&enc);
    printf("After finish: buf_pos=%zu\n", enc.buf_pos);
    printf("Bytes:");
    for (size_t i = 0; i < enc.buf_pos; i++) {
        printf(" %02X", bitstream[i]);
    }
    printf("\n");
    
    /* Now decode */
    vcx_cabac_ctx dec;
    uint8_t dec_state = 64;
    vcx_cabac_decode_init(&dec, bitstream, enc.buf_pos);
    printf("Decoder after init: low=%u range=%u\n", dec.low, dec.range);
    
    int bin = vcx_cabac_decode_bin(&dec, &dec_state);
    printf("Decoded bin: %d (expected 0)\n", bin);
    
    /* Test with bin=1 */
    printf("\n--- Testing bin=1 ---\n");
    memset(bitstream, 0, sizeof(bitstream));
    state = 64;
    vcx_cabac_init(&enc, bitstream, sizeof(bitstream));
    vcx_cabac_encode_bin(&enc, 1, &state);
    printf("After encode 1: low=%u range=%u bits_left=%d state=%d\n",
           enc.low, enc.range, enc.bits_left, state);
    vcx_cabac_finish(&enc);
    printf("Bytes:");
    for (size_t i = 0; i < enc.buf_pos; i++) {
        printf(" %02X", bitstream[i]);
    }
    printf("\n");
    
    dec_state = 64;
    vcx_cabac_decode_init(&dec, bitstream, enc.buf_pos);
    printf("Decoder after init: low=%u range=%u\n", dec.low, dec.range);
    bin = vcx_cabac_decode_bin(&dec, &dec_state);
    printf("Decoded bin: %d (expected 1)\n", bin);
    
    return 0;
}
