// Same draw partition, blocked rate generation and eight-lane time recurrence as Rust.
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N=100000, BLOCK=512, LANES=8 };
static uint32_t (*pairs)[4];
static uint16_t *indices;
static uint64_t packed[65536];
static unsigned bits;
static uint64_t mask;
static double z[N][2], param[5], result[N];
static int patients;
typedef struct { int begin, end; } range;

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return t.tv_sec+t.tv_nsec*1e-9;
}

static void *worker(void *arg) {
    range r=*(range*)arg;
    double rate[BLOCK][2];
    const double dt=1./12, discount=log1p(.035);
    for (int start=r.begin;start<r.end;start+=BLOCK) {
        int count=r.end-start<BLOCK?r.end-start:BLOCK;
        for (int i=0;i<count;i++) {
            if (indices) {
                uint64_t total=0;
                const uint16_t *id=indices+(size_t)(start+i)*patients;
                for (int j=0;j<patients;j++) total+=packed[id[j]];
                uint32_t low=total, high=total>>32;
                rate[i][0]=365.25*(low>>bits)/(low&mask);
                rate[i][1]=365.25*(high>>bits)/(high&mask);
            } else {
                const double *v=z[start+i];
                rate[i][0]=exp(param[0]+param[2]*v[0]);
                rate[i][1]=exp(param[1]+param[3]*v[0]+param[4]*v[1]);
            }
        }
        for (int i=0;i<count;i+=LANES) {
            double a[LANES], b[LANES], p[LANES], o[LANES], s[LANES];
            for (int k=0;k<LANES;k++) {
                double x=rate[i+k][0], y=rate[i+k][1];
                if (!(x>=0 && y>=0 && isfinite(x) && isfinite(y))) abort();
                a[k]=exp(-(fmax(x,y)+discount)*dt);
                b[k]=exp(-(y+discount)*dt);
                p[k]=.82-.54; o[k]=.54;
                s[k]=.41;
            }
            for (int j=1;j<240;j++) {
                for (int k=0;k<LANES;k++) {
                    p[k]*=a[k]; o[k]*=b[k];
                    s[k]+=p[k]+o[k];
                }
            }
            for (int k=0;k<LANES;k++) {
                p[k]*=a[k]; o[k]*=b[k];
                result[start+i+k]=dt*(s[k]+.5*(p[k]+o[k]));
            }
        }
    }
    return NULL;
}

static void load(const char *path,void *buffer,size_t bytes) {
    FILE *f=fopen(path,"rb");
    if (!f || !buffer || fread(buffer,1,bytes,f)!=bytes || fgetc(f)!=EOF) exit(2);
    fclose(f);
}

int main(int argc,char **argv) {
    if (argc!=4) return 1;
    int threads=atoi(argv[1]);
    patients=atoi(argv[3]);
    if (threads<1 || threads>64 || N%(threads*LANES) || patients<=0 || patients>65536) return 2;
    pthread_t handles[64];
    range ranges[64];
    load("target/param.bin",param,sizeof param);
    load("target/draws.bin",z,sizeof z);
    if (!strcmp(argv[2],"bootstrap")) {
        size_t n=(size_t)patients*N;
        indices=malloc(n*sizeof *indices);
        pairs=malloc(patients*sizeof *pairs);
        load("target/index.bin",indices,n*sizeof *indices);
        load("target/pairs.bin",pairs,patients*sizeof *pairs);
        uint64_t longest=0;
        for (int i=0;i<patients;i++) {
            if (pairs[i][0]>longest) longest=pairs[i][0];
            if (pairs[i][2]>longest) longest=pairs[i][2];
            if (pairs[i][1]>1 || pairs[i][3]>1) return 3;
        }
        while ((1ULL<<bits)<=longest*patients) bits++;
        if (((uint64_t)patients<<bits)>UINT32_MAX) return 3;
        mask=(1ULL<<bits)-1;
        for (int i=0;i<patients;i++) {
            uint32_t *v=pairs[i];
            packed[i]=(v[0]|(v[1]<<bits)) | ((uint64_t)(v[2]|(v[3]<<bits))<<32);
        }
        for (size_t i=0;i<n;i++) if (indices[i]>=patients) return 3;
    }
    for (int rep=0;rep<10;rep++) {
        double start=now();
        for (int i=0;i<threads;i++) {
            ranges[i]=(range){N*i/threads,N*(i+1)/threads};
            if (pthread_create(handles+i,NULL,worker,ranges+i)) return 4;
        }
        for (int i=0;i<threads;i++) if (pthread_join(handles[i],NULL)) return 5;
        double elapsed=now()-start,sum=0;
        for (int i=0;i<N;i++) sum+=result[i];
        printf("%.12f %.17g\n",elapsed,sum);
    }
    FILE *f=fopen("target/clang.bin","wb");
    if (!f || fwrite(result,sizeof(double),N,f)!=N) return 6;
    return fclose(f);
}
