"""Compare every clock against an unmodified pre-refactor c-model directory.

Builds two temporary observers; compares common architectural state and memory/
stream transactions, not C struct padding or removed simulator bookkeeping.
Requires the project compiler directory for producing independent programs.
"""
import argparse
from pathlib import Path
import random
import subprocess
import sys
import tempfile

FIELDS = 'rd_en read_consume wr_en rd_addr wr_addr byte_enable write_source latch_en latch_slot latch_field compute_en accumulate post_en forward_en slot k k_count neurons batch forward_slot post_col input_pop output_push pc'.split()
NEW = 'mem.read mem.consume mem.write mem.read_address mem.write_address mem.byte_enable mem.write_source latch.enable latch.slot latch.field mac.enable mac.accumulate post.enable post.forward tile.slot mac.k mac.k_count tile.neurons tile.batch post.forward_slot post.column stream.pop stream.push pc'.split()
BRIDGE = r'''
#include "npu.h"
#include "sim.h"
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
static Npu n;
static void value(uint64_t x) { printf("%" PRIu64 " ",x); }
static void line(Line128 x) { for(unsigned j=0;j<4;j++) value(x.lane[j]); }
int main(int argc,char **argv) {
    if(argc!=6) return 2;
    npu_init(&n);char error[256];
    if(!sram_load_hex(&n.sram,argv[1],error,sizeof error) || !stream_load_binary(&n.stream,argv[2])) return 3;
    SET_BATCH
    n.stream.regs.input_available_cycle=strtoul(argv[4],NULL,0);
    n.stream.regs.output_available_cycle=strtoul(argv[5],NULL,0);
    for(unsigned limit=0;limit<100000 && !CR.done && !n.error;limit++) {
        PRE_STEP
        bool ok=npu_step(&n);
        CONTROL
        value(n.cycle);value(ok);
        CONTROLS
        value(CR.pc);value(CR.next_pc);value(CR.state);value(CR.step);
        line(CR.ir);value(CR.instruction.opcode);value(CR.instruction.src);value(CR.instruction.dest);value(CR.instruction.dims);value(CR.instruction.flags);
        value(CR.done);value(CR.loop_active);value(CR.loop_remaining);value(CR.loop_pc);
        value(CR.cycles);value(CR.instructions);value(CR.bus_stall_cycles);
        value(MR.valid);value(MR.complete);value(MR.neurons);value(MR.batch);value(MR.next_k);value(MR.k_count);value(MR.compute_slot);value(MR.post_next);value(MR.useful_macs);value(MR.compute_cycles);
        for(unsigned s=0;s<2;s++) for(unsigned f=0;f<4;f++) {line(SLOT[s].operand[f]);value(SLOT[s].loaded[f]);}
        for(unsigned v=0;v<4;v++) for(unsigned j=0;j<4;j++) {value(ACC);value(ACC_VALID);}
        STAGES
        value(RESULT.valid);value(RESULT.neurons);value(RESULT.batch);line(RESULT.tile);
        value(COLLECTING);value(NEXT_COLUMN);
        value(n.sram.regs.response.valid);line(n.sram.regs.response.tile);value(n.sram.regs.reads);value(n.sram.regs.writes);
        value(n.stream.regs.input_index);value(n.stream.regs.output_count);
        for(size_t i=0;i<n.stream.regs.output_count;i++) line(n.stream.regs.output[i]);
        WRITE_OBSERVATION
        putchar('\n');
    }
    uint64_t hash=14695981039346656037ULL;
    for(unsigned i=0;i<SRAM_LINES;i++) for(unsigned b=0;b<16;b++) {
        hash^=(uint8_t)line_byte(n.sram.regs.memory[i],b);hash*=1099511628211ULL;
    }
    value(hash);putchar('\n');return n.error?1:0;
}
'''

def bridge(old):
    s=BRIDGE
    if old:
        changes={'SET_BATCH':'n.controller.expected_batch=strtoul(argv[3],NULL,0);','PRE_STEP':'','CONTROL':'Control c=n.wires.control.payload;',
            'CR':'n.controller.regs','MR':'n.mac.regs','SLOT':'n.mac.regs.slot','ACC':'n.mac.cell[v][j].regs.accumulator','ACC_VALID':'n.mac.cell[v][j].regs.valid',
            'RESULT':'n.scale.regs.result','COLLECTING':'n.scale.regs.collecting','NEXT_COLUMN':'n.scale.regs.next_column',
            'STAGES':'''for(unsigned v=0;v<4;v++) {
                AccLane a=n.activation.lane[v].regs.output;ByteLane b=n.scale.lane[v].regs.output;
                value(a.value);value(a.valid);value(a.valid?a.tag.column:0);
                value(b.value);value(b.valid);value(b.valid?b.tag.column:0);
            }''',
            'WRITE_OBSERVATION':'if(c.wr_en) line(n.sram.regs.memory[c.wr_addr/16]);'}
        changes['CONTROLS']=''.join('value(c.'+f+');' for f in FIELDS)
    else:
        changes={'SET_BATCH':'n.expected_batch=strtoul(argv[3],NULL,0);',
            'PRE_STEP':'CoreInputs in=stream_inputs(&n.stream,n.sram.regs.response,n.cycle+1,n.expected_batch);CoreEval e;core_eval(&n.core,&in,&e);',
            'CONTROL':'Control c=e.wires.controller.control;',
            'CR':'n.core.controller','MR':'n.core.mac','SLOT':'n.core.operand.slot','ACC':'n.core.mac.cell[v][j].accumulator','ACC_VALID':'n.core.mac.cell[v][j].valid',
            'RESULT':'n.core.post.result','COLLECTING':'n.core.post.collecting','NEXT_COLUMN':'n.core.post.next_column',
            'STAGES':'''for(unsigned v=0;v<4;v++) {
                bool av=n.core.post.act_header.valid && (n.core.post.act_header.lane_mask&(1u<<v));
                bool bv=n.core.post.scale_header.valid && (n.core.post.scale_header.lane_mask&(1u<<v));
                value(n.core.post.activation[v].value);value(av);value(av?n.core.post.act_header.column:0);
                value(n.core.post.scale[v].value);value(bv);value(bv?n.core.post.scale_header.column:0);
            }''',
            'WRITE_OBSERVATION':'if(c.mem.write) line(n.sram.regs.memory[c.mem.write_address/16]);'}
        changes['CONTROLS']=''.join('value(c.'+f+');' for f in NEW)
    # Replace longer names first: CONTROL must not capture CONTROLS.
    for key in sorted(changes,key=len,reverse=True):s=s.replace(key,changes[key])
    return s

def build(root,dest,old):
    source=dest.with_suffix('.c');source.write_text(bridge(old))
    sources=sorted(f for f in (root/'src').rglob('*.c') if f.name!='main.c')
    subprocess.run(['cc','-std=c99','-O2','-Wall','-Wextra','-Werror','-DNPU_LOG_FLOW=0','-DNPU_LOG_PORTS=0','-I'+str(root/'include'),str(source),*map(str,sources),'-o',str(dest)],check=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--baseline-dir',type=Path,required=True);p.add_argument('--compiler',type=Path,required=True)
    a=p.parse_args();root=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(a.compiler.resolve()))
    from compiler import compile_model,write_hex
    from isa import encode_program,Instruction,Op,ENTRY_PC,SRAM_BYTES
    from verify import pack_tensor
    import numpy as np
    count=clocks=0
    with tempfile.TemporaryDirectory(prefix='npu-equivalence-') as tmp:
        t=Path(tmp);old=t/'old';new=t/'new';build(a.baseline_dir.resolve(),old,True);build(root,new,False)
        def compare(image,data,batch,delay):
            nonlocal count,clocks
            write_hex(t/'sram.hex',image);(t/'input.bin').write_bytes(data)
            args=[str(t/'sram.hex'),str(t/'input.bin'),str(batch),str(delay[0]),str(delay[1])]
            results=[subprocess.run([str(exe),*args],capture_output=True,text=True) for exe in (old,new)]
            assert results[0].returncode==results[1].returncode==0,[r.stderr for r in results]
            x,y=[r.stdout.splitlines() for r in results]
            if x!=y:
                mismatch=next((i for i,(l,r) in enumerate(zip(x,y)) if l!=r),min(len(x),len(y)))
                raise AssertionError(f'case {count}, edge {mismatch+1}:\nOLD {x[mismatch:mismatch+1]}\nNEW {y[mismatch:mismatch+1]}')
            count+=1;clocks+=len(x)-1
        rng=random.Random(42)
        for shape in ((4,4),(4,8,8,2),(5,6,3),(1,1),(4,3,8)):
            layers=[dict(weights=[[rng.randrange(-12,13) for _ in range(k)] for _ in range(n)],bias=[rng.randrange(-100,101) for _ in range(n)],multiplier=3,shift=7,activation='relu' if i<len(shape)-2 else 'none',input_scale=1.0,output_scale=1.0) for i,(k,n) in enumerate(zip(shape,shape[1:]))]
            for batch in range(1,5):
                data=pack_tensor(np.array([[rng.randrange(-128,128) for _ in range(shape[0])] for _ in range(batch)]))
                for forward in (False,True):
                    c=compile_model(layers,batch,forward);image=c.image(encode_program(c.instructions))
                    for delay in ((0,0),(rng.randrange(5,80),rng.randrange(200,500))):compare(image,data,batch,delay)
        # Loop retirement, response retention and repeated stream transfers.
        program=[Instruction(Op.LOOP_START,src=3,dest=ENTRY_PC+16),Instruction(Op.STREAM_LOAD,dest=0xC0000,dims=16),Instruction(Op.STREAM_STORE,src=0xC0000,dims=16),Instruction(Op.LOOP_END,dest=ENTRY_PC+16),Instruction(Op.HALT)]
        image=bytearray(SRAM_BYTES);code=encode_program(program);image[ENTRY_PC:ENTRY_PC+len(code)]=code
        compare(image,bytes(range(48)),4,(19,67))
    print(f'Differential state/transactions: {count} programs, {clocks} edges identical; final SRAM hashes identical')
if __name__=='__main__':main()
