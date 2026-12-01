#ifndef SRAM_H
#define SRAM_H
#include "types.h"
typedef struct
{
    Line128 memory[SRAM_LINES];
    TileSignal response;
    uint64_t reads, writes;
} SramRegisters;


typedef struct { SramRegisters regs; } Sram;
typedef struct { MemReq request; TileSignal response; bool write; Fault fault; } SramEval;
SramEval sram_eval(const Sram *,MemReq,bool consume);
void sram_commit(Sram *,const SramEval *);
#endif
