static void compound138(Model& m) {
    auto decode=[](H x){return std::bit_cast<float>(U(x)<<16);};
    auto check121=[&](B lhs,B rhs,B out,U count,bool product,const char* label) {
        need(sizeOf(lhs)==2*count && sizeOf(rhs)==2*count && sizeOf(out)==2*count,label);
        const H* a=data(lhs);
        const H* b=data(rhs);
        const H* c=data(out);
        for (U i=0;i<count;++i) {
            float x=decode(a[i]),y=decode(b[i]);
            H expected=bf(product ? x*y : x+y);
            if (expected!=c[i]) throw std::runtime_error(label);
        }
    };
    for (U j=0;j<4;++j) {
        auto& z=m.n[j];
        auto& written=m.a.written;
        const U start=2+21*j;
        need(written[start+20]==z.hidden && written[start+13]==z.residual &&
             written[start+12]==z.o && written[start+19]==z.down &&
             written[start+16]==z.up && written[start+17]==z.silu &&
             written[start+18]==z.active,"binding121");
        B input=j<2 ? m.x[j] : m.n[j-2].hidden;
        check121(input,z.o,z.residual,T,false,"residual121");
        check121(z.silu,z.up,z.active,F,true,"product121");
        check121(z.residual,z.down,z.hidden,T,false,"hidden121");
    }
}
