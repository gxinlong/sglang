// Fixed-shape experiment adapter for the SGLang-pinned FA3 implementation.
// The kernel and scheduler are compiled from the pinned upstream headers.
#include "flash_fwd_launch_template.h"
#ifndef FA3_PACK_GQA
#define FA3_PACK_GQA 1
#endif
#ifndef FA3_PAGED_TMA
#define FA3_PAGED_TMA 0
#endif
#ifndef FA3_DENSE_REPACK
#define FA3_DENSE_REPACK 0
#endif

#if FA3_DENSE_REPACK
// Gather arbitrary physical pages, and transpose V without changing FP8 bits.
// This preparation runs on every invocation and is included in Graph timings.
__global__ void fa3_pack_kv(const uint8_t* k, const uint8_t* v, uint8_t* kp, uint8_t* vp,
                           const int* pages, const int* used_k, int length) {
    __shared__ uint8_t tile[32][33];
    int x=threadIdx.x, y=threadIdx.y;
    int token=int(blockIdx.x)*32, dim=int(blockIdx.y)*32, head=blockIdx.z;
    int used=min(length,used_k[0]);
    #pragma unroll
    for (int i=0;i<32;i+=8) {
        int t=token+y+i;
        if (t<length) {
            uint8_t kval=0,vval=0;
            if (t<used) {
                int physical=pages[t/64];
                size_t src=(size_t(physical)*64+(t%64))*512+head*256+dim+x;
                kval=k[src]; vval=v[src];
            }
            kp[(size_t(head)*length+t)*256+dim+x]=kval;
            tile[y+i][x]=vval;
        }
    }
    __syncthreads();
    #pragma unroll
    for (int i=0;i<32;i+=8) {
        if (token+x<length) vp[(size_t(head)*256+dim+y+i)*length+token+x]=tile[x][y+i];
    }
}
#endif

extern "C" int fa3_launch(void* q, void* k, void* v, void* o, void* lse,
                          int* page_table, int* used_k, int* cu_q, int* workspace,
                          int q_len, int table_pages, int pool_pages,
                          void* stream_ptr, void* k_packed=nullptr, void* v_packed=nullptr) {
    Flash_fwd_params p{};
    p.q_ptr=q; p.k_ptr=k; p.v_ptr=v; p.o_ptr=o; p.softmax_lse_ptr=lse;
    p.q_row_stride=32*256; p.q_head_stride=256;
    p.k_row_stride=p.v_row_stride=2*256;
    p.k_head_stride=p.v_head_stride=256;
    p.k_batch_stride=p.v_batch_stride=64*2*256;
    p.v_dim_stride=1;
    p.o_row_stride=32*256; p.o_head_stride=256;
    p.h=32; p.h_k=2; p.b=1; p.b_k=1;
    p.seqlen_q=p.total_q=q_len; p.seqlen_q_rounded=(q_len+127)/128*128;
    p.seqlen_k=table_pages*64; p.total_k=pool_pages*64;
    p.seqlen_k_rounded=(p.seqlen_k+127)/128*128;
    p.d=p.dv=p.d_rounded=p.dv_rounded=256;
    p.scale_softmax=0.0625f; p.p_dropout=1.f; p.rp_dropout=1.f;
    p.window_size_left=-1; p.window_size_right=0;
    p.is_e4m3=true; p.is_causal=true;
    p.cu_seqlens_q=cu_q; p.seqused_k=used_k;
    p.page_table=page_table; p.page_table_batch_stride=table_pages;
    p.page_size=64; p.num_pages=pool_pages;
    p.pagedkv_tma=bool(FA3_PAGED_TMA);
    p.num_splits=1; p.pack_gqa=bool(FA3_PACK_GQA);
    p.arch=90; p.num_sm=132;
    p.varlen_sort_batches=true; p.head_swizzle=true; p.prepare_varlen_pdl=true;
    p.num_splits_dynamic_ptr=workspace;
    p.num_m_blocks_ptr=workspace+4;
    p.varlen_batch_idx_ptr=workspace+8;
    p.num_nheads_in_l2_ptr=workspace+12;
    p.tile_count_semaphore=workspace+16;
    p.tile_count_semaphore_offset=16;
#if FA3_DENSE_REPACK
    int length=table_pages*64;
    fa3_pack_kv<<<dim3((length+31)/32,8,2),dim3(32,8),0,reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
        static_cast<const uint8_t*>(k),static_cast<const uint8_t*>(v),
        static_cast<uint8_t*>(k_packed),static_cast<uint8_t*>(v_packed),page_table,used_k,length);
    p.k_ptr=k_packed; p.v_ptr=v_packed; p.page_table=nullptr;
    p.k_row_stride=256; p.k_head_stride=int64_t(length)*256; p.k_batch_stride=int64_t(length)*512;
    p.v_row_stride=1; p.v_dim_stride=length; p.v_head_stride=int64_t(length)*256; p.v_batch_stride=int64_t(length)*512;
    p.total_k=length; p.page_size=0; p.num_pages=0;
#endif
    run_flash_fwd<90,256,256,1,cutlass::float_e4m3_t,cutlass::bfloat16_t,
                  true,false,false,true,!bool(FA3_PAGED_TMA||FA3_DENSE_REPACK),false,false,false,bool(FA3_PACK_GQA),false,bool(FA3_DENSE_REPACK),false,false>(
        p, reinterpret_cast<cudaStream_t>(stream_ptr));
    return int(cudaGetLastError());
}
