#include "sram.h"
SramEval sram_eval(const Sram *s,MemReq req,bool consume)
{
    SramEval e={.request=req,.response=s->regs.response};
    if((req.en && !isa_address(req.address,0,SRAM_BYTES)) ||
       (consume && !s->regs.response.valid) ||
       (req.en && !req.we && s->regs.response.valid && !consume)) {
        e.fault.code=FAULT_MEMORY; return e;
    }
    if(consume) e.response.valid=false;
    if(req.en) {
        if(req.we) e.write=true;
        else e.response=(TileSignal){s->regs.memory[req.address/16],true};
    }
    return e;
}
void sram_commit(Sram *s,const SramEval *e)
{
    s->regs.response=e->response;
    if(e->request.en && !e->request.we) s->regs.reads++;
    if(e->write) {
        for(uint32_t b=0;b<16;b++) if(e->request.byte_enable & (1u<<b))
            line_set_byte(&s->regs.memory[e->request.address/16],b,(uint8_t)line_byte(e->request.data,b));
        s->regs.writes++;
    }
}
