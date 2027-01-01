    // Independently derive ordered buffer identities from allocation ordinals.
    void bind138(U label,P pipeline,std::initializer_list<B> buffers,
                 U nx,U ny,U threads,const void* arg,size_t bytes,const U* length) {
        const U node=label/17,stage=label%17;
        auto& written=m.a.written;
        auto& fixed=m.a.fixed;
        auto b=[&](U i)->B{return written[2+21*node+i];};
        auto prev=[&](U i)->B{return written[2+21*(node&~1u)+i];};
        B base=node<2?written[node]:written[2+21*(node-2)+20];
        auto verify=[&](P expected,std::initializer_list<B> list){
            need(pipeline==expected && list.size()==buffers.size() &&
                 std::equal(list.begin(),list.end(),buffers.begin()),"binding138");
        };
        auto proj=[&](U role,U src,U dst){
            const U offset=2+22*(node/2)+3*role;
            const U shape[]={2048,jobs[role].n,jobs[role].k,0};
            need(arg && bytes==sizeof(shape) && !length && !memcmp(arg,shape,sizeof(shape)) &&
                 nx*64==shape[1] && ny==32 && threads==128,"projection138");
            verify(role==0?r.plain:r.local,
                   {b(src),fixed[offset],fixed[offset+1],fixed[offset+2],b(dst)});
        };
        if (stage==4 || stage==5 || stage==7) {
            const U start=2048*(node%2);
            need(arg && bytes==sizeof(start) && !length && !memcmp(arg,&start,sizeof(start)),
                 "offset138");
        }
        switch (stage) {
            case 0: verify(r.rms,{base,b(0)}); break;
            case 1: proj(0,0,1); break;
            case 2: proj(1,0,2); break;
            case 3: proj(2,0,3); break;
            case 4: verify(r.rotate,{b(1),b(4),fixed[0]}); break;
            case 5: verify(r.rotate,{b(2),b(5),fixed[0]}); break;
            case 6: verify(r.append,{b(5),b(3),b(6),b(7),b(8)}); break;
            case 7: verify(r.expand,{b(5),b(3),prev(6),prev(7),prev(8),b(9),b(10)}); break;
            case 8: {
                const int64_t strides[]={10485760,128,5120,1};
                need(arg && bytes==sizeof(strides) && !memcmp(arg,strides,sizeof(strides)) &&
                     length && *length==2048*(1u+node%2) && nx==32 && ny==40 && threads==128,
                     "context138");
                verify(r.attend,{b(4),b(9),b(10),b(11)});
                break;
            }
            case 9: proj(3,11,12); break;
            case 10: verify(r.add,{base,b(12),b(13)}); break;
            case 11: verify(r.rms,{b(13),b(14)}); break;
            case 12: proj(4,14,15); break;
            case 13: proj(5,14,16); break;
            case 14: verify(r.activate,{b(15),b(16),b(17),b(18)}); break;
            case 15: proj(6,18,19); break;
            case 16: verify(r.add,{b(13),b(19),b(20)}); break;
            default: need(false,"stage138");
        }
    }
