/* Host-only observation. Reads old state + proposed updates; never drives wires. */
#include "sim.h"
#include <stdio.h>

static const char *opcode_name(uint32_t op)
{
    switch(op) {
    case OP_STREAM_LOAD:return "STREAM_LOAD"; case OP_EXEC_MAC:return "EXEC_MAC";
    case OP_POST_PROC:return "POST_PROC"; case OP_FORWARD:return "FORWARD";
    case OP_STREAM_STORE:return "STREAM_STORE"; case OP_LOOP_START:return "LOOP_START";
    case OP_LOOP_END:return "LOOP_END"; case OP_LOAD_OPERAND:return "LOAD_OPERAND";
    case OP_HALT:return "HALT"; default:return "-";
    }
}
const char *activation_name(unsigned mode)
{
    static const char *names[]={"bypass","ReLU","LeakyReLU","ClippedReLU"};
    return mode<4?names[mode]:"invalid";
}
static void trace_fault(const Npu *n,const CoreEval *e,Fault f)
{
    const ControllerRegisters *r=&n->core.controller;
    uint64_t cycle=n->cycle;
    switch(f.code) {
    case FAULT_CONTROLLER:log_error(cycle,"Controller","invalid instruction/state at pc=0x%05X state=%u opcode=0x%X",r->pc,r->state,r->state==CTRL_DECODE?e->wires.controller.decoded.opcode:r->instruction.opcode);break;
    case FAULT_OPERAND:log_error(cycle,"MAC","invalid operands, config, accumulation or forwarding pc=0x%05X",r->pc);break;
    case FAULT_POST:log_error(cycle,"MAC","POST requires matching live accumulators, ordered columns and valid CFG");break;
    case FAULT_PE_READOUT:log_error(cycle,"MAC","POST readout requires a valid PE neuron=%u vector=%u",f.neuron,f.vector);break;
    case FAULT_FEEDBACK:log_error(cycle,"MAC PE","feedback requires a valid accumulator neuron=%u vector=%u",f.neuron,f.vector);break;
    case FAULT_OVERFLOW:log_error(cycle,"MAC PE","INT32 overflow neuron=%u vector=%u",f.neuron,f.vector);break;
    case FAULT_ACTIVATION:log_error(cycle,"Activation PE","invalid activation / scale configuration lane=%u",f.vector);break;
    case FAULT_SCALE:log_error(cycle,"Scale PE","invalid multiplier / shift lane=%u",f.vector);break;
    case FAULT_PACK:log_error(cycle,"Result packer","invalid column order, lane mask or pipeline context");break;
    case FAULT_MEMORY:log_error(cycle,"SRAM","port conflict, invalid address or invalid transfer");break;
    case FAULT_STREAM:log_error(cycle,"Stream","invalid stream handshake");break;
    case FAULT_NONE:break;
    }
}
void trace_cycle(const Npu *n,const CoreInputs *in,const CoreEval *e,Fault fault)
{
    uint64_t cycle=n->cycle;
    log_cycle_begin(cycle);
    if(fault.code) { trace_fault(n,e,fault); return; }
    Control c=e->wires.controller.control;
    const ControllerRegisters *r=&n->core.controller;
    const PostRegisters *p=&n->core.post;
    static const char *states[]={"FETCH","RESPONSE","DECODE","DISPATCH","UPDATE"};
    const char *name=r->state==CTRL_DISPATCH || r->state==CTRL_UPDATE?opcode_name(r->instruction.opcode):"-";
    log_flow(cycle,"Controller",states[r->state],"pc=0x%05X opcode=%s step=%u status=%u",r->pc,name,r->step,e->wires.controller.execution);
    if(logging_ports_enabled()) {
        log_block_begin("Controller");
        printf("  pc=0x%05X state=%s step=%u mem_valid=%u input_valid=%u output_ready=%u\n",r->pc,states[r->state],r->step,in->memory.valid,in->stream.input_valid,in->stream.output_ready);
        printf("  rd=%u rd_addr=0x%05X consume=%u wr=%u wr_addr=0x%05X byte_en=%04X source=%u\n",c.mem.read,c.mem.read_address,c.mem.consume,c.mem.write,c.mem.write_address,c.mem.byte_enable,c.mem.write_source);
        printf("  latch=%u slot=%u field=%u compute=%u k=%u/%u N=%u V=%u accumulate=%u post=%u column=%u forward=%u target=%u input_pop=%u output_push=%u\n",c.latch.enable,c.latch.slot,c.latch.field,c.mac.enable,c.mac.k,c.mac.k_count,c.tile.neurons,c.tile.batch,c.mac.accumulate,c.post.enable,c.post.column,c.post.forward,c.post.forward_slot,c.stream.pop,c.stream.push);
        log_block_begin("SRAM");
        printf("  rd_en=%u rd_addr=%05X wr_en=%u wr_addr=%05X byte_enable=%04X response_valid=%u consume=%u\n",c.mem.read,c.mem.read_address,c.mem.write,c.mem.write_address,c.mem.byte_enable,in->memory.valid,c.mem.consume);
        log_line("read_response",in->memory.tile);log_line("stream_write",in->input.tile);log_line("post_write",p->result.tile);
    }
    if(c.mem.read) log_flow(cycle,"SRAM","READ","address=0x%05X line=%u available_cycle=%llu",c.mem.read_address,c.mem.read_address/16,(unsigned long long)(cycle+1));
    if(c.mem.write) log_flow(cycle,"SRAM","WRITE","address=0x%05X byte_enable=0x%04X source=%s",c.mem.write_address,c.mem.byte_enable,c.mem.write_source==WRITE_STREAM?"stream":"post");
    if(logging_ports_enabled()) {
        log_block_begin("Stream endpoint");
        printf("  input_valid=%u output_ready=%u input_pop=%u output_push=%u response_valid=%u\n",in->stream.input_valid,in->stream.output_ready,c.stream.pop,c.stream.push,in->memory.valid);
        log_line("input_data",in->input.tile);log_line("output_data",in->memory.tile);
    }
    if(c.stream.pop) log_flow(cycle,"Stream","INPUT","beat=%zu",n->stream.regs.input_index);
    if(c.stream.push) log_flow(cycle,"Stream","OUTPUT","beat=%zu",n->stream.regs.output_count);
    if(logging_ports_enabled()) {
        log_block_begin("MAC array");
        printf("  compute=%u k=%u/%u slot=%u N=%u batch=%u retain=%u post=%u column=%u complete=%u\n",c.mac.enable,c.mac.k,c.mac.k_count,c.tile.slot,c.tile.neurons,c.tile.batch,c.mac.accumulate,c.post.enable,c.post.column,n->core.mac.complete);
        for(unsigned slot=0;slot<2;slot++) for(unsigned field=0;field<4;field++) {
            char label[48];snprintf(label,sizeof label,"slot%u.field%u valid=%u",slot,field,n->core.operand.slot[slot].loaded[field]);
            log_line(label,n->core.operand.slot[slot].operand[field]);
        }
    }
    if(c.latch.enable) { static const char *fields[]={"X","W","B","CFG"};log_flow(cycle,"MAC","LATCH","slot=%u field=%s",c.latch.slot,fields[c.latch.field]); }
    if(c.post.forward) log_flow(cycle,"MAC","FORWARD","slot=%u N=%u V=%u",c.post.forward_slot,c.tile.neurons,c.tile.batch);
    if(c.mac.enable) log_flow(cycle,"MAC","COMPUTE","pc=0x%05X slot=%u k=%u active=%u/16 useful_MACs_this_clock=%u",c.pc,c.tile.slot,c.mac.k,c.tile.neurons*c.tile.batch,c.tile.neurons*c.tile.batch);
    if(c.post.enable) log_flow(cycle,"MAC","READOUT","pc=0x%05X col=%u lanes=%u",c.pc,c.post.column,c.tile.batch);
    /* Preserve legacy event order: neuron first, then vector. */
    for(uint32_t j=0;j<4;j++) for(uint32_t v=0;v<4;v++) {
        MacPeDatapath d=e->wires.mac.pe[v][j];bool en=e->wires.mac.enabled[v][j];
        if(logging_ports_enabled()) {
            log_block_begin("MAC PE");
            printf("  cell[%u][%u] enable=%u x=%d w=%d product=%d addend=%d acc=%d valid=%u\n",v,j,en,e->wires.operand.x[v],e->wires.operand.weight[j],en?d.product:0,en?d.addend:0,n->core.mac.cell[v][j].accumulator,n->core.mac.cell[v][j].valid);
        }
        if(en) log_flow(cycle,"MAC PE","PE","pc=0x%05X k=%u r=%u v=%u acc=%d x=%d w=%d product=%d prior=%d",c.pc,c.mac.k,j,v,e->next.mac.cell[v][j].accumulator,d.x,d.w,d.product,d.addend);
    }
    for(uint32_t v=0;v<4;v++) {
        ColumnReadout read=e->wires.mac.readout;
        bool valid=read.valid && (read.lane_mask&(1u<<v));
        int32_t value=read.value[v];
        uint32_t column=valid?read.column:0;
        Line128 cfg=valid?read.config:(Line128){{0}};
        if(logging_ports_enabled()) {
            log_block_begin("Activation PE");
            printf("  lane=%u in_valid=%u in=%d out_valid=%u out=%d column=%u mode=%s\n",v,valid,value,(p->act_header.valid && (p->act_header.lane_mask&(1u<<v))!=0),p->activation[v].value,column,activation_name(cfg.lane[2]));
        }
        if(valid) log_flow(cycle,"Activation PE","ACT","pc=0x%05X col=%u lane=%u in=%d out=%d mode=%s available_cycle=%llu",c.pc,column,v,value,e->wires.post.activation[v].value,activation_name(cfg.lane[2]),(unsigned long long)(cycle+1));
        valid=p->act_header.valid && (p->act_header.lane_mask&(1u<<v));
        value=p->activation[v].value;
        column=valid?p->act_header.column:0;
        cfg=valid?p->context.config:(Line128){{0}};
        if(logging_ports_enabled()) {
            log_block_begin("Scale PE");
            printf("  lane=%u in_valid=%u in=%d M=%u S=%u out_valid=%u out=%d column=%u\n",v,valid,value,cfg.lane[0],cfg.lane[1],(p->scale_header.valid && (p->scale_header.lane_mask&(1u<<v))!=0),p->scale[v].value,column);
        }
        if(valid) log_flow(cycle,"Scale PE","SCALE","pc=0x%05X col=%u lane=%u in=%d out=%d available_cycle=%llu",c.pc,column,v,value,e->wires.post.scale[v].value,(unsigned long long)(cycle+1));
    }
    if(logging_ports_enabled()) {
        log_block_begin("Result packer");
        printf("  collecting=%u next_column=%u capture=%u result_valid=%u\n",p->collecting,p->next_column,e->wires.post.capture,p->result.valid);
        log_line("result",p->result.tile);
    }
    if(e->wires.post.capture) {
        uint32_t column=p->scale_header.column;
        log_flow(cycle,"Result packer","PACK","pc=0x%05X col=%u bytes=%u layout=4*vector+neuron",c.pc,column,p->context.batch);
        if(e->next.post.result.valid) {
            Line128 tile=e->next.post.result.tile;
            log_flow(cycle,"Scale","RESULT","pc=0x%05X available_cycle=%llu tile=%08X_%08X_%08X_%08X",c.pc,(unsigned long long)(cycle+1),tile.lane[3],tile.lane[2],tile.lane[1],tile.lane[0]);
        }
    }
}
