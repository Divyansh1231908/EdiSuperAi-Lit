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
#define R_IN 2.6f
#define R_OUT 15.0f
#define TW 8192         // disk texture: angle
#define TH 1536         // disk texture: radius
#define SPIN 1.6f       // turns per loop at the inner edge
#define LAYERS 5        // slices through the thickness of the disk
#define FLARE_R (R_IN*powf(SPIN,2/3.f)) // orbit that takes exactly one loop

typedef struct { float phi, y, om, tau, I, temp, flare; } Hit; // everything static per crossing
typedef struct { uint32_t at; uint8_t n; float sky[3]; } Ray;
typedef struct { Hit*h; Ray*r; uint32_t n, cap, nr, rcap; uint32_t*px; } Row;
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
static float fbm(float a,float r,int fx,float fy,int oct,float gain,int seed){
  float sum=0,amp=1,tot=0;
  for(int o=0;o<oct;o++){ sum+=amp*noise2(a*fx,r*fy,fx,seed+o); tot+=amp; amp*=gain; fx*=2; fy*=2; }
  return sum/tot;
}
static void make_tex(int s){
  tex[s]=malloc(sizeof(float)*TW*TH);
  #pragma omp parallel for
  for(int y=0;y<TH;y++) for(int x=0;x<TW;x++){
    float a=(float)x/TW,r=(float)y/TH; int k=s*100;
    // Warp the coordinates first: turbulence folds the streaks into wisps and eddies.
    float wa=fbm(a,r,9,8,4,.55f,k+20)-.5f, wr=fbm(a,r,11,7,4,.55f,k+30)-.5f;
    float A=a+.055f*wa, R=r+.075f*wr;
    float n=fbm(A,R,6,14,7,.66f,k), rid=1-fabsf(2*fbm(A,R,8,20,5,.55f,k+40)-1);
    float clump=fbm(A,R,5,4,3,.5f,k+50);
    float d=powf(smooth(.30f,.74f,n),1.8f)*.9f+powf(smooth(.72f,1,rid),3)*.45f;
    tex[s][y*TW+x]=d*(.12f+1.9f*smooth(.25f,.78f,clump));
  }
}
static float sample(int s,float phi,float y){ // y already in texel units
  float x=phi/TAU; x=(x-floorf(x))*TW; int i=(int)x%TW,j=y,i2=(i+1)%TW; float u=x-floorf(x),w=y-j,*t=tex[s];
  return (t[j*TW+i]*(1-u)+t[j*TW+i2]*u)*(1-w)+(t[(j+1)*TW+i]*(1-u)+t[(j+1)*TW+i2]*u)*w;
}

static void sky(V d,float*o){ // faint galactic band, bent by gravity; elsewhere true black
  V n=norm(v(.50f,.80f,.33f)); float lat=dot(d,n)+.10f*(noise3(mul(d,3),4)-.5f);
  float f=0,l=0,a=.5f,s=5; for(int k=0;k<7;k++){ f+=a*noise3(mul(d,s),k); l+=a*noise3(mul(d,s*1.3f),k+20); a*=.58f; s*=2.03f; }
  f/=1.17f; l/=1.17f;
  float band=expf(-lat*lat/.045f), dust=smooth(.42f,.60f,l+.10f*expf(-lat*lat/.006f));
  float g=band*powf(smooth(.30f,.85f,f),1.6f)*(1-.92f*dust)*.030f;
  o[0]=g*.60f; o[1]=g*.58f; o[2]=g*.80f;
}

static void push(Row*q,V c,V d,int layer,float s){
  float R=sqrtf(c.x*c.x+c.z*c.z); if(R<=R_IN||R>=R_OUT) return;
  float beta=sqrtf(.5f/(R-1)); V u=norm(d); float mu=-dot(v(-c.z/R,0,c.x/R),u);
  float g=sqrtf(1-1/R)*sqrtf(1-beta*beta)/(1-beta*mu);
  float edge=smooth(R_IN,R_IN+.7f,R)*(1-smooth(7,R_OUT,R));
  float path=fminf(1/(fabsf(u.y)+.05f),5); // grazing rays cross more gas
  Hit h; h.om=SPIN*TAU*powf(R_IN/R,1.5f); h.phi=atan2f(c.z,c.x)+.02f*s;
  h.y=clampf((R+.03f*s-R_IN)/(R_OUT-R_IN),0,.998f)*(TH-1);
  h.tau=edge*expf(-1.6f*s*s)*path*.62f/(LAYERS*.5f)*2.2f;
  h.I=powf(3.3f/R,1.9f)*powf(g/.8f,2.6f);
  h.temp=4150*powf(3.2f/R,.70f)*powf(g/.8f,1.0f);
  float dr=(R-FLARE_R)/.22f; h.flare=expf(-dr*dr);
  if(q->n==q->cap){q->cap=q->cap?q->cap*2:4096;q->h=realloc(q->h,sizeof(Hit)*q->cap);}
  q->h[q->n++]=h;
}

static void trace(V p,V d,Row*q,float jit){ // jit: random slice offset, so slices never show
  if(q->nr==q->rcap){q->rcap=q->rcap?q->rcap*2:4096;q->r=realloc(q->r,sizeof(Ray)*q->rcap);}
  Ray o; memset(&o,0,sizeof o); o.at=q->n; V hh=cross(p,d); float h2=dot(hh,hh); int fell=0,pass=0;
  for(int it=0;it<4000;it++){
    float r=sqrtf(dot(p,p));
    if(r<1.01f){fell=1;break;}
    if(r>45&&dot(p,d)>0) break;
    float dt=clampf(.035f*r,.012f,.9f); if(r<16.5f) dt=fminf(dt,.03f+.10f*fabsf(p.y)+.012f*r);
    #define ACC(q) mul(q,-1.5f*h2/powf(dot(q,q),2.5f))
    V k1=ACC(p), pm=add(p,add(mul(d,dt/2),mul(k1,dt*dt/8))), k2=ACC(pm);
    V pn=add(p,add(mul(d,dt),mul(k2,dt*dt/2))), k3=ACC(pn);
    V dn=add(d,mul(add(k1,add(mul(k2,4),k3)),dt/6));
    if(p.y*pn.y<0&&sqrtf(dot(p,p))<30) pass++;
    if(r<17&&pass<=3&&q->n-o.at<60){
      float A=.007f*sqrtf(p.x*p.x+p.z*p.z),B=.007f*sqrtf(pn.x*pn.x+pn.z*pn.z);
      for(int i=0;i<LAYERS;i++){ int L=p.y>0?LAYERS-1-i:i; float s=2.f*(L+jit)/(LAYERS-1)-1;
        float a=p.y-s*A,b=pn.y-s*B; if(a*b<0){float f=a/(a-b); push(q,add(mul(p,1-f),mul(pn,f)),d,L,s);} }
    }
    p=pn; d=dn;
  }
  o.n=q->n-o.at; if(!fell) sky(norm(d),o.sky);
  q->r[q->nr++]=o;
}

static float bb[1024][3];
static void make_bb(void){ // blackbody colour, 1000 K to 12000 K, linear RGB
  for(int i=0;i<1024;i++){ float T=(1000+11000*i/1023.f)/100,r,g,b;
    r=T<=66?255:329.7f*powf(T-60,-.1332f); g=T<=66?99.47f*logf(T)-161.12f:288.12f*powf(T-60,-.0755f);
    b=T>=66?255:T<=19?0:138.52f*logf(T-10)-305.04f;
    float c[3]={r,g,b}; for(int k=0;k<3;k++) bb[i][k]=powf(clampf(c[k]/255,0,1),2.2f); }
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
  make_tex(0); make_tex(1); make_bb();
  Row*rows=calloc(H,sizeof(Row));
  // Camera: just above the disk plane, rolled for a diagonal sweep, hole below the clock.
  float el=8*PI/180, D=32, roll=-24*PI/180, fovw=15.5f/D, cy=.585f;
  V cam=v(0,D*sinf(el),D*cosf(el)), fw=norm(mul(cam,-1)), rt=norm(cross(fw,v(0,1,0))), up=cross(rt,fw);
  #pragma omp parallel for schedule(dynamic,4)
  for(int y=0;y<H;y++){ Row*q=&rows[y]; q->px=malloc(sizeof(uint32_t)*(W+1));
    for(int x=0;x<W;x++){ q->px[x]=q->nr;
      V dir=v(0,0,0); int ss=2;
      for(int pass=0;pass<2;pass++) for(int k=0;k<(pass?ss*ss:1);k++){
        float ox=pass?(k%ss+.5f)/ss:.5f, oy=pass?(k/ss+.5f)/ss:.5f;
        float sx=((x+ox)/W-.5f)*fovw, sy=(cy*H-(y+oy))/W*fovw;
        float a=sx*cosf(roll)-sy*sinf(roll), b=sx*sinf(roll)+sy*cosf(roll);
        dir=norm(add(fw,add(mul(rt,a),mul(up,b))));
        if(pass) trace(cam,dir,q,hash(x*7+k%ss,y*7+k/ss,5)-.5f);
        else { V c=cross(cam,dir); float imp=sqrtf(dot(c,c)); if(imp>2.50f&&imp<2.80f) ss=6; } // hairline photon ring
      } }
    q->px[W]=q->nr; }
  // Stars are unresolved points, so they are placed on screen rather than stretched by the lens.
  float*stars=calloc(3*W*H,sizeof(float)); uint8_t*sph=calloc(W*H,1),*sn=calloc(W*H,1);
  int ns=1500; for(int i=0;i<ns;i++){
    float X=hash(i,1,9)*W,Y=hash(i,2,9)*H,m=hash(i,3,9),z=W/1080.f; m=.010f*powf(1-m*.9985f,-.95f);
    if(m>3)m=3;
    float dx=(X-.5f*W)/W,dy=(Y-cy*H)/W; if(dx*dx+dy*dy<.045f) continue;
    float c=hash(i,4,9),s=(.62f+.16f*fminf(m,2))*z; float col[3]={1.15f-.5f*c,.92f-.06f*c,.62f+.6f*c};
    int R=ceilf(9*z); for(int b=-R;b<=R;b++)for(int a=-R;a<=R;a++){int U=X+a,Q=Y+b; if(U<0||Q<0||U>=W||Q>=H)continue;
      float ex=U+.5f-X,ey=Q+.5f-Y,e=ex*ex+ey*ey,w=m*(expf(-e/(2*s*s))+.012f*expf(-e/(9*z*z))); if(w<.0008f)continue;
      for(int k=0;k<3;k++) stars[(Q*W+U)*3+k]+=w*col[k];
      sph[Q*W+U]=hash(i,5,9)*255; sn[Q*W+U]=1+(int)(hash(i,6,9)*4);} }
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
    for(int y=0;y<H;y++){ Row*q=&rows[y]; for(int x=0;x<W;x++){ float acc[3]={0,0,0},Ts=0; int cnt=q->px[x+1]-q->px[x];
      for(uint32_t ri=q->px[x];ri<q->px[x+1];ri++){ Ray*ray=&q->r[ri]; float T=1;
        for(int i=0;i<ray->n&&T>.01f;i++){ Hit*k=&q->h[ray->at+i];
          float m=(w0*sample(0,k->phi-k->om*(p0-.5f),k->y)+w1*sample(1,k->phi-k->om*(p1-.5f)+1.7f,k->y));
          m=fmaxf(0,.30f+(m-.30f)*nrm);
          float fl=0; if(k->flare>.004f){ // hot spot with a sheared tail, one orbit per loop
            float a=(k->phi-TAU*t)/TAU-.80f; a-=floorf(a); // 0 = head going forward, 1 = just behind it
            float b=1-a; fl=k->flare*(expf(-b*9)*smooth(0,.03f,b))*(.5f+1.2f*m); }
          float rho=.035f+m*1.25f+fl*.8f, al=1-expf(-k->tau*rho);
          float te=k->temp*(.70f+.42f*fminf(m,1.3f)+.55f*fl); int bi=clampf((te-1000)/11000*1023,0,1023);
          float I=k->I*(.10f+1.25f*m+3.2f*fl)*T*al*.95f;
          for(int j=0;j<3;j++) acc[j]+=I*bb[bi][j];
          T*=1-al;
        }
        for(int j=0;j<3;j++) acc[j]+=T*ray->sky[j];
        Ts+=T;
      }
      int id=y*W+x; float tw=sn[id]?.80f+.20f*sinf(TAU*(sn[id]*t+sph[id]/255.f)):0;
      for(int j=0;j<3;j++) img[id*3+j]=(acc[j]+Ts*stars[id*3+j]*tw)/cnt;
    } }
    #pragma omp parallel for
    for(int y=0;y<bh;y++)for(int x=0;x<bw;x++){ float a[3]={0,0,0}; int n=0;
      for(int j=0;j<B;j++)for(int i=0;i<B;i++){int X=x*B+i,Y=y*B+j; if(X<W&&Y<H){n++;for(int c=0;c<3;c++)a[c]+=img[(Y*W+X)*3+c];}}
      for(int c=0;c<3;c++) b0[(y*bw+x)*3+c]=b1[(y*bw+x)*3+c]=a[c]/n; }
    blur(b0,tmp,bw,bh,W*.012f/B); blur(b1,tmp,bw,bh,W*.055f/B);
    #pragma omp parallel for
    for(int y=0;y<H;y++)for(int x=0;x<W;x++){
      float X=clampf((x+.5f)/B-.5f,0,bw-1.001f),Y=clampf((y+.5f)/B-.5f,0,bh-1.001f); int i=X,j=Y; float u=X-i,z=Y-j;
      float dith=hash(x,y,1)+hash(x,y,2)-1; // static dither: hides banding, compresses well
      float rgb[3]; for(int c=0;c<3;c++){
        #define L(b) ((b[(j*bw+i)*3+c]*(1-u)+b[(j*bw+i+1)*3+c]*u)*(1-z)+(b[((j+1)*bw+i)*3+c]*(1-u)+b[((j+1)*bw+i+1)*3+c]*u)*z)
        rgb[c]=fmaxf(0,img[(y*W+x)*3+c]*.86f+L(b0)*.13f+L(b1)*.05f-.0005f); }
      // Filmic curve on brightness, blended with per-channel so highlights roll off to white.
      float lum=.2126f*rgb[0]+.7152f*rgb[1]+.0722f*rgb[2]+1e-6f, k=1.15f;
      #define FILM(x) ((x)*(2.51f*(x)+.03f*.6f+.10f)/((x)*(2.43f*(x)+.59f)+.14f))
      float sc=FILM(lum*k*.6f)/lum;
      for(int c=0;c<3;c++){ float pc=FILM(rgb[c]*k*.6f), l=clampf(.65f*pc+.35f*fminf(rgb[c]*sc,1),0,1);
        float s=l<=.0031308f?12.92f*l:1.055f*powf(l,1/2.4f)-.055f;
        s=s*255; if(s>.4f) s+=dith*.8f*clampf(s,0,1);
        out[(y*W+x)*3+c]=clampf(s+.5f,0,255);
      } }
    fwrite(out,1,3*W*H,stdout);
  }
  return 0;
}
