#include "sim.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

static Npu n;
static void dispatch(uint32_t opcode,uint32_t dims,uint32_t flags)
{
    n.core.controller.state=CTRL_DISPATCH;
    n.core.controller.instruction=(Instruction){.opcode=opcode,.dims=dims,.flags=flags};
    n.core.controller.step=0;
}
static void setup(void)
{
    npu_init(&n);
    for(uint32_t s=0;s<2;s++) {
        for(uint32_t f=0;f<4;f++) n.core.operand.slot[s].loaded[f]=true;
        n.core.operand.slot[s].operand[OPERAND_CFG]=(Line128){{1,0,ACT_RELU,0}};
    }
}
static int32_t expected[4][4];
static void calculate(void)
{
    const int8_t x[4][4]={{1,2,3,4},{2,1,0,3},{1,0,2,1},{0,1,1,2}};
    const int8_t w[4][4]={{1,1,1,1},{1,-1,1,-1},{-1,1,-1,1},{2,1,-1,1}};
    const int32_t bias[4]={1,2,-3,4};
    for(uint32_t v=0;v<4;v++) for(uint32_t k=0;k<4;k++) {
        line_set_byte(&n.core.operand.slot[0].operand[OPERAND_X],4*v+k,(uint8_t)x[v][k]);
        line_set_byte(&n.core.operand.slot[0].operand[OPERAND_W],4*v+k,(uint8_t)w[v][k]);
    }
    for(uint32_t j=0;j<4;j++) n.core.operand.slot[0].operand[OPERAND_B].lane[j]=(uint32_t)bias[j];
    dispatch(OP_EXEC_MAC,0x444,0);
    for(uint32_t k=0;k<4;k++) {
        /* Evaluation is repeatable and does not mutate any state. */
        Core before=n.core;CoreEval e,a;
        CoreInputs in=stream_inputs(&n.stream,n.sram.regs.response,n.cycle+1,0);
        core_eval(&n.core,&in,&e);core_eval(&n.core,&in,&a);
        assert(!memcmp(&before,&n.core,sizeof before));
        assert(!e.fault.code && !a.fault.code);
        assert(npu_step(&n));
        for(uint32_t v=0;v<4;v++) for(uint32_t j=0;j<4;j++) {
            expected[v][j]=(k?expected[v][j]:bias[j])+x[v][k]*w[j][k];
            assert(n.core.mac.cell[v][j].accumulator==expected[v][j]);
            assert(n.core.mac.cell[v][j].accumulator==e.next.mac.cell[v][j].accumulator);
        }
    }
    assert(n.core.mac.useful_macs==64 && n.core.mac.compute_cycles==4);
}
static void pipeline(void)
{
    setup();calculate();dispatch(OP_POST_PROC,0x44,0);
    for(uint32_t step=0;step<6;step++) {
        assert(npu_step(&n));
        assert(n.core.post.act_header.valid==(step<4));
        assert(n.core.post.scale_header.valid==(step>=1 && step<=4));
        if(step<4) assert(n.core.post.act_header.column==step);
        if(step>=1 && step<=4) assert(n.core.post.scale_header.column==step-1);
        assert(n.core.post.result.valid==(step==5));
        if(step>=2) assert(n.core.post.next_column==step-1);
    }
    for(uint32_t v=0;v<4;v++) for(uint32_t j=0;j<4;j++) {
        assert(line_byte(n.core.post.result.tile,4*v+j)==(expected[v][j]<0?0:expected[v][j]));
        assert(!n.core.mac.cell[v][j].valid);
    }
    dispatch(OP_FORWARD,0x44,0);n.core.controller.instruction.dest=1;
    assert(npu_step(&n));
    assert(!memcmp(&n.core.operand.slot[1].operand[OPERAND_X],&n.core.post.result.tile,16));
    assert(n.core.post.result.valid);
}
static void retention(void)
{
    setup();calculate();
    for(uint32_t i=0;i<4;i++) {
        n.core.operand.slot[0].operand[OPERAND_X].lane[i]=1;
        n.core.operand.slot[0].operand[OPERAND_W].lane[i]=2;
        n.core.operand.slot[0].operand[OPERAND_B].lane[i]=1000;
    }
    dispatch(OP_EXEC_MAC,0x144,2);assert(npu_step(&n));
    for(uint32_t v=0;v<4;v++) for(uint32_t j=0;j<4;j++) assert(n.core.mac.cell[v][j].accumulator==expected[v][j]+2);
    dispatch(OP_EXEC_MAC,0x112,0);assert(npu_step(&n));
    for(uint32_t v=0;v<4;v++) for(uint32_t j=0;j<4;j++)
        assert(n.core.mac.cell[v][j].accumulator==(v==0 && j<2?1002:expected[v][j]+2));
}
static void atomic_faults(void)
{
    for(uint32_t neg=0;neg<2;neg++) {
        setup();calculate();
        for(uint32_t i=0;i<4;i++) {
            n.core.operand.slot[0].operand[OPERAND_X].lane[i]=1;
            n.core.operand.slot[0].operand[OPERAND_W].lane[i]=neg?255:1;
            n.core.operand.slot[0].operand[OPERAND_B].lane[i]=0;
        }
        n.core.operand.slot[0].operand[OPERAND_B].lane[3]=neg?(uint32_t)INT32_MIN:INT32_MAX;
        dispatch(OP_EXEC_MAC,0x144,0);Core before=n.core;
        assert(!npu_step(&n));assert(n.core.fault.code==FAULT_OVERFLOW);
        n.core.fault=before.fault;assert(!memcmp(&n.core,&before,sizeof before));
    }
    setup();calculate();dispatch(OP_POST_PROC,0x44,0);
    assert(npu_step(&n));assert(npu_step(&n));
    n.core.post.scale_header.column=3;Core before=n.core;
    assert(!npu_step(&n) && n.core.fault.code==FAULT_PACK);
    n.core.fault=before.fault;assert(!memcmp(&n.core,&before,sizeof before));
    /* Compact stage headers still detect missing lanes and invalid dimensions. */
    setup();calculate();dispatch(OP_POST_PROC,0x44,0);
    assert(npu_step(&n));n.core.post.act_header.lane_mask=7;
    assert(!npu_step(&n) && n.core.fault.code==FAULT_PACK);
    setup();calculate();dispatch(OP_POST_PROC,0x44,0);
    assert(npu_step(&n));assert(npu_step(&n));
    n.core.post.context.neurons=16;n.core.post.next_column=7;n.core.post.scale_header.column=7;
    assert(!npu_step(&n) && n.core.fault.code==FAULT_PACK);
    setup();calculate();n.core.mac.cell[3][0].valid=false;dispatch(OP_POST_PROC,0x44,0);
    assert(!npu_step(&n) && n.core.fault.code==FAULT_PE_READOUT);
    setup();calculate();n.core.mac.cell[3][3].valid=false;dispatch(OP_EXEC_MAC,0x144,2);
    assert(!npu_step(&n) && n.core.fault.code==FAULT_FEEDBACK);
    /* A downstream fault cancels a simultaneous SRAM write AND stream pop. */
    setup();dispatch(OP_STREAM_LOAD,16,0);n.core.controller.instruction.dest=ACTIVATION_BASE;
    n.stream.regs.input_count=1;n.stream.regs.input[0]=(Line128){{1,2,3,4}};
    n.core.post.act_header=(StageHeader){15,0,true};
    n.core.post.collecting=true;n.core.post.context.batch=4;n.core.post.context.neurons=4;
    n.core.post.context.config=(Line128){{0,0,0,0}};
    before=n.core;
    assert(!npu_step(&n));assert(n.core.fault.code==FAULT_SCALE);
    assert(!n.sram.regs.writes && !n.sram.regs.memory[ACTIVATION_BASE/16].lane[0] && !n.stream.regs.input_index);
    n.core.fault=before.fault;assert(!memcmp(&n.core,&before,sizeof before));
    /* Memory rejection also cancels controller retirement and stream pop. */
    setup();dispatch(OP_STREAM_LOAD,16,0);n.core.controller.instruction.dest=1;
    n.stream.regs.input_count=1;before=n.core;
    assert(!npu_step(&n) && n.core.fault.code==FAULT_MEMORY);
    assert(!n.stream.regs.input_index);n.core.fault=before.fault;assert(!memcmp(&n.core,&before,sizeof before));
}
static void memory_contract(void)
{
    static Sram s;memset(&s,0,sizeof s);
    MemReq q={.en=true,.we=true,.address=ACTIVATION_BASE,.data={{0xAABBCCDD,0,0,0x99887766}},.byte_enable=0x8001};
    SramEval e=sram_eval(&s,q,false);assert(!e.fault.code);sram_commit(&s,&e);
    assert(s.regs.memory[ACTIVATION_BASE/16].lane[0]==0xDD && s.regs.memory[ACTIVATION_BASE/16].lane[3]==0x99000000);
    q.we=false;e=sram_eval(&s,q,false);assert(!s.regs.response.valid && e.response.valid);sram_commit(&s,&e);
    e=sram_eval(&s,(MemReq){0},false);assert(e.response.valid);sram_commit(&s,&e);
    e=sram_eval(&s,q,false);assert(e.fault.code==FAULT_MEMORY && s.regs.reads==1);
    q.address=SRAM_BYTES-16;e=sram_eval(&s,q,true);assert(!e.fault.code && e.response.valid);sram_commit(&s,&e);
    e=sram_eval(&s,(MemReq){0},true);sram_commit(&s,&e);assert(!s.regs.response.valid);
    e=sram_eval(&s,(MemReq){0},true);assert(e.fault.code==FAULT_MEMORY);
    q.address=SRAM_BYTES;e=sram_eval(&s,q,false);assert(e.fault.code==FAULT_MEMORY);
}
static void stream_contract(void)
{
    setup();dispatch(OP_STREAM_STORE,16,0);n.core.controller.instruction.src=ACTIVATION_BASE;
    n.sram.regs.memory[ACTIVATION_BASE/16]=(Line128){{1,2,3,4}};
    n.stream.regs.output_available_cycle=20;
    assert(npu_step(&n));assert(n.core.controller.step==1 && n.sram.regs.response.valid);
    for(uint32_t i=2;i<20;i++) {
        CoreInputs in=stream_inputs(&n.stream,n.sram.regs.response,i,0);CoreEval e;
        core_eval(&n.core,&in,&e);
        assert(e.out.output_valid && !e.out.output_fire && !e.out.read_consume);
        assert(e.out.output_data.lane[0]==1);assert(npu_step(&n));
        assert(n.core.controller.step==1 && n.sram.regs.reads==1);
    }
    assert(npu_step(&n));assert(n.stream.regs.output_count==1 && !n.sram.regs.response.valid);
    assert(n.core.controller.bus_stall_cycles==18);
}

static void test_rounding(void)
{
    assert(scale_clamp_value(1, 1, 1) == 0);
    assert(scale_clamp_value(3, 1, 1) == 2);
    assert(scale_clamp_value(5, 1, 1) == 2);
    assert(scale_clamp_value(-1, 1, 1) == 0);
    assert(scale_clamp_value(-3, 1, 1) == -2);
    assert(scale_clamp_value(-5, 1, 1) == -2);
    assert(scale_clamp_value(INT32_MIN, INT32_MAX, 62) == -1);
    assert(scale_clamp_value(INT32_MAX, INT32_MAX, 62) == 1);
    assert(scale_clamp_value(INT32_MIN, INT32_MAX, 0) == -128);
    assert(scale_clamp_value(INT32_MAX, INT32_MAX, 0) == 127);
}
/* Standalone SRAM driver validates masked writes and atomic rejection. */

static void test_activation_math(void)
{
    const int32_t values[] = {INT32_MIN,-129,-7,-5,-3,-1,0,1,127,128,INT32_MAX};
    for (unsigned i=0; i<sizeof values/sizeof values[0]; i++) {
        int32_t x=values[i], y;
        assert(activation_value(x,ACT_BYPASS,0,&y) && y==x);
        assert(activation_value(x,ACT_RELU,0,&y) && y==(x<0 ? 0 : x));
        assert(activation_value(x,ACT_CLIPPED_RELU,6,&y) && y==(x<0 ? 0 : x>6 ? 6 : x));
        assert(activation_value(x,ACT_LEAKY_RELU,0,&y) && y==x);
    }
    const int32_t in[]={-1,-3,-5,-7,INT32_MIN};
    const int32_t out[]={0,-2,-2,-4,INT32_MIN/2};
    for (unsigned i=0; i<5; i++) { int32_t y; assert(activation_value(in[i],ACT_LEAKY_RELU,1,&y) && y==out[i]); }
    int32_t y=123;
    assert(activation_value(INT32_MIN,ACT_LEAKY_RELU,31,&y) && y==-1);
    assert(!activation_value(0,4,0,&y));
    assert(!activation_value(0,ACT_LEAKY_RELU,32,&y));
    assert(!activation_value(0,ACT_CLIPPED_RELU,0,&y));
    assert(!activation_value(0,ACT_RELU,1,&y));
    assert(pe_round_shift(INT64_MIN,1)==INT64_MIN/2);
    assert(pe_round_shift(INT64_MIN,62)==-2);
}
int main(void) {
    test_rounding();test_activation_math();memory_contract();stream_contract();
    pipeline();retention();atomic_faults();
    puts("Typed netlist: math, edges, stage tags, forwarding, stalls, masked writes and atomic faults passed");
    return 0;
}
