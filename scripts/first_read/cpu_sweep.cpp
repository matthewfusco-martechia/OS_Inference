// Synthetic Accelerate output partitions, run only on the M4.
#define ACCELERATE_NEW_LAPACK 1
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <cstdlib>
#include <vector>
#include <random>
#include <time.h>

static void measure(int m, int n, int k) {
    std::vector<float> x(m*k), w(n*k), y(m*n), control(m*n);
    std::mt19937 rng(819);
    for (auto &v:x) v = std::ldexp(float(int(rng()%255)-127),-int(rng()%12));
    for (auto &v:w) v = std::ldexp(float(int(rng()%255)-127),-int(8+rng()%12));
    float *a = x.data(), *b = w.data(), *z = y.data();
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,m,n,k,1,a,k,b,k,0,control.data(),n);
    for (int parts : {1, 2, 4, 8}) for (int rows : {0,1}) {
        if (parts==1 && rows) continue;
        double times[3];
        for(int i=0;i<3;i++){
            auto start=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            auto run=^(size_t p) {
                int r0 = rows ? (m*p/parts) : 0, r1 = rows ? (m*(p+1)/parts) : m;
                int c0 = rows ? 0 : (n*p/parts), c1 = rows ? n : (n*(p+1)/parts);
                cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,r1-r0,c1-c0,k,1,a+r0*k,k,b+c0*k,k,0,z+r0*n+c0,n);
            };
            if(parts==1)run(0);
            else dispatch_apply(parts,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),run);
            times[i]=1e-6*(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-start);
        }
        std::sort(times,times+3);
        printf("%d x %d x %d, jobs %d %s, %.1f ms %.2f TF/s same %d\n",
          m,n,k,parts,rows?"rows":"cols",times[1],2.0*m*n*k/times[1]*1e-9,int(y==control));
        fflush(stdout);
    }
}
int main(){
    measure(8191,5632,5120);
    measure(8191,1600,17408);
    measure(3072,17408,5120);
    measure(8191,2304,5120);
}
