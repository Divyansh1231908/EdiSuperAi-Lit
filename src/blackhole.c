// Seamlessly looping, ray-traced Schwarzschild black hole for phone wallpapers.
// Writes raw rgb24 frames to stdout. Units: Schwarzschild radius = 1.
//   blackhole WIDTH HEIGHT FRAMES [ONLY_FRAME]
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define PI 3.14159265358979f
#define TAU (2*PI)
#define SS 2            // supersampling per axis
#define MAXHIT 3        // disk crossings kept per ray (direct, lensed, photon ring)
#define R_IN 2.6f
#define R_OUT 15.0f
#define TW 4096         // disk texture: angle
#define TH 1024         // disk texture: radius
#define SPIN 1.15f      // turns per loop at the inner edge

typedef struct { float r, phi, g; } Hit;
typedef struct { Hit h[MAXHIT]; uint8_t n; float star[3], tw; uint8_t twn; } Ray;
typedef struct { float x, y, z; } V;
static V v(float x,float y,float z){V a={x,y,z};return a;}
static V add(V a,V b){return v(a.x+b.x,a.y+b.y,a.z+b.z);}
static V mul(V a,float s){return v(a.x*s,a.y*s,a.z*s);}
static float dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
static V cross(V a,V b){return v(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);}
static V norm(V a){return mul(a,1/sqrtf(dot(a,a)));}
static float clampf(float x,float a,float b){return x<a?a:x>b?b:x;}
static float smooth(float a,float b,float x){x=clampf((x-a)/(b-a),0,1);return x*x*(3-2*x);}

static float hash(int x,int y,int z){
  uint32_t h=(uint32_t)x*374761393u+(uint32_t)y*668265263u+(uint32_t)z*2147483647u;
  h=(h^(h>>13))*1274126177u; h^=h>>16; h*=2246822519u; h^=h>>13;
  return (h>>8)/16777216.0f;
}
static int wrap(int a,int n){a%=n;return a<0?a+n:a;}
static float noise2(float x,float y,int px,int seed){ // periodic in x
  int i=floorf(x),j=floorf(y); float u=x-i,w=y-j; u=u*u*(3-2*u); w=w*w*(3-2*w);
  int a=wrap(i,px),b=wrap(i+1,px);
  return (hash(a,j,seed)*(1-u)+hash(b,j,seed)*u)*(1-w)+(hash(a,j+1,seed)*(1-u)+hash(b,j+1,seed)*u)*w;
}
static float noise3(V p,int s){
  int i=floorf(p.x),j=floorf(p.y),k=floorf(p.z); float f[3]={p.x-i,p.y-j,p.z-k},r=0;
  for(int c=0;c<3;c++) f[c]=f[c]*f[c]*(3-2*f[c]);
  for(int c=0;c<8;c++){int a=c&1,b=c>>1&1,d=c>>2;
    r+=hash(i+a,j+b,k+d+s*999)*(a?f[0]:1-f[0])*(b?f[1]:1-f[1])*(d?f[2]:1-f[2]);}
  return r;
}

static float *tex[2];
static void make_tex(int s){
  tex[s]=malloc(sizeof(float)*TW*TH);
  #pragma omp parallel for
  for(int y=0;y<TH;y++) for(int x=0;x<TW;x++){
    float a=(float)x/TW,r=(float)y/TH,sum=0,amp=.5f,tot=0; int fx=5; float fy=9;
    for(int o=0;o<6;o++){ // streaks: far finer radially than along the orbit
      sum+=amp*noise2(a*fx,r*fy,fx,s*50+o); tot+=amp; amp*=.62f; fx*=2; fy*=2.05f; }
    float n=sum/tot, clump=noise2(a*7,r*5,7,s*50+20);
    tex[s][y*TW+x]=powf(smooth(.24f,.80f,n),1.7f)*(.45f+1.1f*clump);
  }
}
static float sample(int s,float phi,float r){
  float x=phi/TAU; x=(x-floorf(x))*TW; float y=clampf((r-R_IN)/(R_OUT-R_IN),0,.999f)*(TH-1);
  int i=(int)x%TW,j=y; float u=x-floorf(x),w=y-j; int i2=(i+1)%TW; float*t=tex[s];
  return (t[j*TW+i]*(1-u)+t[j*TW+i2]*u)*(1-w)+(t[(j+1)*TW+i]*(1-u)+t[(j+1)*TW+i2]*u)*w;
}

static void sky(V d,Ray*o){
  o->star[0]=o->star[1]=o->star[2]=0; o->twn=0; o->tw=0;
  for(int layer=0;layer<2;layer++){
    float sc=layer?95:42; V p=mul(d,sc); int i=floorf(p.x),j=floorf(p.y),k=floorf(p.z);
    for(int a=-1;a<2;a++)for(int b=-1;b<2;b++)for(int c=-1;c<2;c++){
      int X=i+a,Y=j+b,Z=k+c; if(hash(X,Y,Z+7000*layer)>.036f) continue;
      V q=norm(v(X+hash(X,Y,Z+11),Y+hash(X,Y,Z+22),Z+hash(X,Y,Z+33)));
      V e=add(d,mul(q,-1)); float m=hash(X,Y,Z+44); m=m*m*m*m;
      float s=.00050f+.00050f*m, w=expf(-dot(e,e)/(s*s))*(.10f+1.5f*m)*(layer?.6f:1);
      if(w<.002f) continue;
      float t=hash(X,Y,Z+55);
      o->star[0]+=w*(.72f+.35f*t); o->star[1]+=w*.84f; o->star[2]+=w*(1.12f-.35f*t);
      o->tw=hash(X,Y,Z+66)*TAU; o->twn=1+(int)(hash(X,Y,Z+77)*4);
    }
  }
  float n=noise3(mul(d,5),1)*.55f+noise3(mul(d,11),2)*.28f+noise3(mul(d,23),3)*.17f;
  n=smooth(.50f,.85f,n)*.0022f; // whisper of dust, elsewhere true black
  o->star[0]+=n*.55f; o->star[1]+=n*.6f; o->star[2]+=n;
}

static void trace(V p,V d,Ray*o){
  o->n=0; V hh=cross(p,d); float h2=dot(hh,hh);
  for(int it=0;it<4000;it++){
    float r2=dot(p,p),r=sqrtf(r2);
    if(r<1.01f){o->star[0]=o->star[1]=o->star[2]=0;o->twn=0;return;}
    if(r>45&&dot(p,d)>0) break;
    float dt=clampf(.035f*r,.012f,.9f); if(r<16) dt=fminf(dt,.03f+.10f*fabsf(p.y)+.012f*r);
    #define ACC(q) mul(q,-1.5f*h2/powf(dot(q,q),2.5f))
    V k1=ACC(p), pm=add(p,add(mul(d,dt/2),mul(k1,dt*dt/8))), k2=ACC(pm);
    V pn=add(p,add(mul(d,dt),mul(k2,dt*dt/2))), k3=ACC(pn);
    V dn=add(d,mul(add(k1,add(mul(k2,4),k3)),dt/6));
    if(p.y*pn.y<0&&o->n<MAXHIT){
      float f=p.y/(p.y-pn.y); V c=add(mul(p,1-f),mul(pn,f)); float R=sqrtf(c.x*c.x+c.z*c.z);
      if(R>R_IN&&R<R_OUT){
        float beta=sqrtf(.5f/(R-1)); V orb=v(-c.z/R,0,c.x/R);
        float mu=-dot(orb,norm(d)); // photon travels opposite to our ray
        float g=sqrtf(1-1/R)*sqrtf(1-beta*beta)/(1-beta*mu);
        Hit h={R,atan2f(c.z,c.x),g}; o->h[o->n++]=h;
      }
    }
    p=pn; d=dn;
  }
  sky(norm(d),o);
}

static void ramp(float t,float*c){ // ember -> amber -> warm white
  static const float K[5][4]={{0,.10f,.006f,.004f},{.3f,.55f,.055f,.012f},{.55f,1,.27f,.045f},{.8f,1,.60f,.24f},{1.15f,1,.88f,.72f}};
  t=clampf(t,0,1.149f); int i=0; while(t>K[i+1][0])i++;
  float f=(t-K[i][0])/(K[i+1][0]-K[i][0]); for(int k=0;k<3;k++)c[k]=K[i][k+1]*(1-f)+K[i+1][k+1]*f;
}

static void blur(float*a,float*tmp,int w,int h,float sig){
  int R=ceilf(sig*3); float*k=malloc(sizeof(float)*(R+1)),s=0;
  for(int i=0;i<=R;i++){k[i]=expf(-.5f*i*i/(sig*sig)); s+=i?2*k[i]:k[i];}
  for(int pass=0;pass<2;pass++){ float*src=pass?tmp:a,*dst=pass?a:tmp;
    #pragma omp parallel for
    for(int y=0;y<h;y++)for(int x=0;x<w;x++){ float q[3]={0,0,0};
      for(int i=-R;i<=R;i++){ int X=pass?x:x+i,Y=pass?y+i:y;
        X=X<0?0:X>=w?w-1:X; Y=Y<0?0:Y>=h?h-1:Y; float m=k[abs(i)]/s;
        for(int c=0;c<3;c++) q[c]+=m*src[(Y*w+X)*3+c]; }
      for(int c=0;c<3;c++) dst[(y*w+x)*3+c]=q[c]; } }
  free(k);
}

int main(int ac,char**av){
  if(ac<4){fprintf(stderr,"usage: blackhole W H FRAMES [ONLY_FRAME]\n");return 1;}
  int W=atoi(av[1]),H=atoi(av[2]),N=atoi(av[3]),only=ac>4?atoi(av[4]):-1;
  int w=W*SS,h=H*SS; make_tex(0); make_tex(1);
  Ray*rays=malloc(sizeof(Ray)*w*h);
  // Camera: just above the disk plane, rolled for a diagonal sweep, hole below the clock.
  float el=9.5f*PI/180, D=32, roll=-24*PI/180, fovw=15.0f/D, cy=.575f;
  V cam=v(0,D*sinf(el),D*cosf(el)), fw=norm(mul(cam,-1)), rt=norm(cross(fw,v(0,1,0))), up=cross(rt,fw);
  #pragma omp parallel for schedule(dynamic,8)
  for(int y=0;y<h;y++)for(int x=0;x<w;x++){
    float sx=((x+.5f)/w-.5f)*fovw, sy=(cy*h-(y+.5f))/w*fovw;
    float a=sx*cosf(roll)-sy*sinf(roll), b=sx*sinf(roll)+sy*cosf(roll);
    trace(cam,norm(add(fw,add(mul(rt,a),mul(up,b)))),&rays[y*w+x]);
  }
  fprintf(stderr,"geodesics done\n");
  const int B=8; int bw=(W+B-1)/B,bh=(H+B-1)/B;
  float*img=malloc(sizeof(float)*3*W*H),*b0=malloc(sizeof(float)*3*bw*bh),*b1=malloc(sizeof(float)*3*bw*bh),*tmp=malloc(sizeof(float)*3*bw*bh);
  uint8_t*out=malloc(3*W*H);
  for(int f=0;f<N;f++){ if(only>=0&&f!=only) continue;
    float t=(float)f/N;
    // Two sheared copies of the gas, half a loop apart. Each is reset while invisible,
    // so orbits stay Keplerian and frame N equals frame 0.
    float p0=t,p1=t+.5f-floorf(t+.5f), w0=.5f-.5f*cosf(TAU*p0), w1=1-w0, nrm=1/sqrtf(w0*w0+w1*w1);
    #pragma omp parallel for schedule(dynamic,8)
    for(int y=0;y<H;y++)for(int x=0;x<W;x++){ float acc[3]={0,0,0};
      for(int s=0;s<SS*SS;s++){ Ray*q=&rays[(y*SS+s/SS)*w+x*SS+s%SS]; float T=1;
        for(int i=0;i<q->n;i++){ Hit*k=&q->h[i];
          float om=SPIN*TAU*powf(R_IN/k->r,1.5f);
          float d0=sample(0,k->phi-om*(p0-.5f),k->r), d1=sample(1,k->phi-om*(p1-.5f)+1.7f,k->r);
          float m=(w0*d0+w1*d1), mean=.33f; m=fmaxf(0,mean+(m-mean)*nrm);
          float edge=smooth(R_IN,R_IN+.5f,k->r)*(1-smooth(6.5f,R_OUT,k->r));
          float g=k->g, temp=powf(3.1f/k->r,.62f)*powf(g/.85f,1.1f);
          float I=(.10f+2.3f*m)*edge*powf(3.4f/k->r,1.25f)*powf(g/.8f,1.9f), c[3];
          ramp(temp*(.62f+.42f*m),c);
          for(int j=0;j<3;j++) acc[j]+=T*I*c[j]*.72f;
          T*=1-clampf((.35f+1.3f*m)*edge,0,.95f);
        }
        float tw=q->twn?.72f+.28f*sinf(TAU*q->twn*t+q->tw):1;
        for(int j=0;j<3;j++) acc[j]+=T*q->star[j]*tw;
      }
      for(int j=0;j<3;j++) img[(y*W+x)*3+j]=acc[j]/(SS*SS);
    }
    #pragma omp parallel for
    for(int y=0;y<bh;y++)for(int x=0;x<bw;x++){ float a[3]={0,0,0}; int n=0;
      for(int j=0;j<B;j++)for(int i=0;i<B;i++){int X=x*B+i,Y=y*B+j; if(X<W&&Y<H){n++;for(int c=0;c<3;c++)a[c]+=img[(Y*W+X)*3+c];}}
      for(int c=0;c<3;c++) b0[(y*bw+x)*3+c]=b1[(y*bw+x)*3+c]=a[c]/n; }
    blur(b0,tmp,bw,bh,W*.012f/B); blur(b1,tmp,bw,bh,W*.055f/B);
    #pragma omp parallel for
    for(int y=0;y<H;y++)for(int x=0;x<W;x++){
      float X=clampf((x+.5f)/B-.5f,0,bw-1.001f),Y=clampf((y+.5f)/B-.5f,0,bh-1.001f); int i=X,j=Y; float u=X-i,z=Y-j;
      float dith=hash(x,y,1)+hash(x,y,2)-1; // static dither: hides banding, compresses well
      for(int c=0;c<3;c++){
        #define L(b) ((b[(j*bw+i)*3+c]*(1-u)+b[(j*bw+i+1)*3+c]*u)*(1-z)+(b[((j+1)*bw+i)*3+c]*(1-u)+b[((j+1)*bw+i+1)*3+c]*u)*z)
        float l=img[(y*W+x)*3+c]*.88f+L(b0)*.12f+L(b1)*.045f;
        l=fmaxf(0,l-.0006f); l=1-expf(-l*1.25f);
        float s=l<=.0031308f?12.92f*l:1.055f*powf(l,1/2.4f)-.055f;
        s=s*255; if(s>.4f) s+=dith*.8f*clampf(s,0,1);
        out[(y*W+x)*3+c]=clampf(s+.5f,0,255);
      } }
    fwrite(out,1,3*W*H,stdout);
  }
  return 0;
}
