#include <math.h>
#include <stdio.h>
#include <time.h>
#define N 100000
static double z[2*N];
static double now(void){
 struct timespec t;
 clock_gettime(CLOCK_MONOTONIC,&t);
 return t.tv_sec+t.tv_nsec*1e-9;
}
__attribute__((noinline)) static double run(const double *input){
 double total=0,dt=1./12,discount=log1p(.035),l=sqrt(.16),m=.06/l,h=sqrt(.09-m*m);
 for(int i=0;i<N;i++){
  double x=exp(-.8+l*input[2*i]),y=exp(-1.5+m*input[2*i]+h*input[2*i+1]);
  double a=exp(-(fmax(x,y)+discount)*dt),b=exp(-(y+discount)*dt);
  double p=1,o=1,s=.41;
  for(int j=1;j<240;j++){p*=a;o*=b;s+=p*.82+(o-p)*.54;}
  p*=a;o*=b;total+=dt*(s+.5*(p*.82+(o-p)*.54));
 }
 return total;
}
int main(int argc,char **argv){
 if(argc!=2)return 1;
 FILE *f=fopen(argv[1],"rb");
 if(!f||fread(z,sizeof(double),2*N,f)!=2*N)return 2;
 fclose(f);
 for(int i=0;i<8;i++){
  __asm__ volatile("" ::: "memory");
  double start=now(),s=run(z);
  printf("%.12f %.17g\n",now()-start,s);
 }
}
