#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <vector>
#include <cstring>
#include <array>
#include <chrono>
using namespace std;
using B=uint8_t;
using U=uint32_t;
using F=float;
constexpr int nfeatures=24, width=32;
constexpr U ringmask=(1u<<24)-1;
void check(bool yes){ if(!yes){fprintf(stderr,"bad input or parameters\n"); exit(1);} }
B readbyte(FILE *f){int i=fgetc(f);check(i!=EOF);return B(i);}
struct Code {
    FILE *file;
    U lo=0,hi=~0u,val=0;
    bool decode;
    Code(FILE *f,bool rd):file(f),decode(rd){
        if(rd)for(int i=0;i<4;i++)val=val*256+readbyte(file);
    }
    int bit(int y,U prob){
        U mid=lo+U((uint64_t(hi-lo)*prob)>>16);
        if(decode)y=val<=mid;
        if(y)hi=mid;else lo=mid+1;
        while((lo^hi)<(1u<<24)){
            if(decode)val=val*256+readbyte(file);
            else fputc(lo>>24,file);
            lo<<=8;hi=(hi<<8)|255;
        }
        return y;
    }
    void finish(){if(!decode)for(int i=0;i<4;i++){fputc(lo>>24,file);lo<<=8;}}
};
struct Cell{
    B tag;
    B counts[15];
};
struct alignas(64) Bucket{
    Cell cells[4];
    B* find(U h){
        B tag=(h>>24)|1;
        for(int i=0;i<4;i++)if(cells[i].tag==tag)return cells[i].counts;
        int id=0,minscore=300;
        for(int i=0;i<4;i++){
            U p=cells[i].counts[0];
            int score=(p&15)+(p>>4);
            if(score<minscore){minscore=score;id=i;}
        }
        Cell& c=cells[id];c=Cell{};c.tag=tag;
        return c.counts;
    }
};
inline U scramble(U x){
    x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;return x^(x>>16);
}
inline int cl(B b){
    if((b|32)>='a'&&(b|32)<='z')return b<'a'?1:2;
    if(b>='0'&&b<='9')return 3;
    if(b==32)return 4;
    if(b>=128)return 5;
    if(b=='\n')return 6;
    if(b<32)return 7;
    if(b=='['||b==']'||b=='<'||b=='>')return 8;
    return 9;
}
struct alignas(64) Model{
    F w[width]={};
};
struct Orbit{
    vector<Bucket> stats;
    vector<U> matches;
    vector<B> ring;
    U mask;
    B step[2][256];
    F odds[256],sigmoid[8193],reliable[256];
    Model bank[4096];
    F calibration[24][256]={};F secondary[24][16][256]={};F matchLog[4096];
    int mode,rate;
    explicit Orbit(int m,int feature,int lr):stats(size_t(1)<<m),matches(1<<22),ring(1<<24),mask(U(stats.size()-1)),mode(feature),rate(lr){
        for(int j=0;j<4096;j++)matchLog[j]=log2f(j+1);
        for(int j=0;j<256;j++){
            int a=j>>4,b=j&15;
            odds[j]=logf((b+0.25f)/(a+0.25f));
            reliable[j]=(a&&b)?0.f : ((b>0)-(a>0))*1.5f;
            for(int y=0;y<2;y++){
                int on=y?b:a,off=y?a:b;
                if(true){
                    if(off>=3)off=(off*3+4)/5;
                }else if(off>=5&&on<=1)off=(off+3)/2;
                if(mode&32){
                    if(off>0&&on==15)off/=2;
                }else if(on==15&&off>1)off=(off+1)/2;
                step[y][j]=y?off*16+min(15,on+1):min(15,on+1)*16+off;
            }
        }
        for(int i=0;i<=8192;i++)sigmoid[i]=1.f/(1.f+expf((4096-i)/320.f));
    }
    void run(FILE *out,Code& c,U n){
        U folded[12]={},hist[20]={},word=0,w1=0,w2=0,w3=0,classes=0,match=0,ptr=0,position=0;
        B prev=0,prev2=0,prev3=0;
        for(U t=0;t<n;t++){
            int value=c.decode?0:readbyte(out);
            U& slot=matches[scramble(hist[5])&(matches.size()-1)];
            if(!match && slot && t-slot<=ringmask){
                ptr=slot;
                if(t>=6 && ptr>=6){
                    U k=0;while(k<min(ptr,64u)&&ring[(ptr-1-k)&ringmask]==ring[(t-1-k)&ringmask])k++;
                    if(k>=5)match=k;
                }
            }
            slot=t;
            U target=ring[ptr&ringmask];
            U keys[nfeatures]={
              0,hist[1],hist[2],hist[3],hist[4],hist[5],hist[7],hist[10],hist[15],
              U(prev2),U(prev3)*256+prev,U(prev2)*256+prev3,classes&65535,classes,
              word,word*1151+w1,word*1151+w2,word*1151+w3,w1*1151+hist[2],(w1*1151+w2)*1151+word,
              classes*257+hist[2],(classes&0xfffff)*257+prev,U(prev+(position&63)*257),word*193+(classes&0xfff)
            };
            
            U hash[nfeatures];
            B* cells[nfeatures];
            U prefix=1,sub=1;
            if(mode&4){
                keys[9]=hist[2]*1151+word;
                keys[11]=prev2;
                keys[13]=classes*257+prev;
                keys[17]=w1*1151+word+(prev<<17);
                keys[18]=word*1151+w3;
                keys[20]=(classes>>8 & 0xfff)*65537+hist[2];
                keys[22]=(classes&0xff)*65536+(position&127)*257+prev;
                keys[23]=(classes&0xffff)*1151+word;
            }
            if(mode&64){
                keys[9]=folded[3];
                keys[11]=folded[5];
                keys[17]=folded[8];
                keys[22]=U(prev2);
                keys[23]=(position%64)*337u+prev;
            }
            int known=0;
            for(int j=0;j<nfeatures;j++){
               hash[j]=scramble(keys[j]+j*0x9e3779b9u);
               __builtin_prefetch(&stats[hash[j]&mask],1);
            }
            for(int q=7;q>=0;q--){
                if(q==3)for(int j=0;j<nfeatures;j++){
                    hash[j]=scramble(hash[j]+prefix*641);__builtin_prefetch(&stats[hash[j]&mask],1);
                }
                if(q==7||q==3){
                    for(int j=0;j<nfeatures;j++){
                        U h=hash[j];
                        
                        cells[j]=stats[h&mask].find(h);
                    }
                    sub=1;
                }
                F features[width];
                B state[nfeatures];
                for(int j=0;j<nfeatures;j++){
                    state[j]=cells[j][sub-1];
                    features[j]=odds[state[j]]+calibration[j][state[j]];
                    if(mode&2)features[j]+=secondary[j][q+(match?8:0)][state[j]];
                }
                if(q==7){
                    known=0;for(int j=1;j<=8;j++)if(state[j])known=j;
                }
                features[24]=match?((target>>q)&1?1.f:-1.f)*matchLog[match]:0;
                features[25]=1;
                for(int j=0;j<6;j++)features[26+j]=reliable[state[j+1]];
                Model& a=bank[prefix];
                Model& b=bank[256+known*16+q+(match?8:0)];
                Model& d=bank[512+prev];
                Model& e=bank[768+(classes&0xff)];
                Model& f=bank[1024+(classes&0xff)*8+q];
                Model& g=bank[3072+known*64+(prefix&63)];
                Model& h=bank[3712+(cl(prev)*32)+(state[3]?16:0)+q+(match?8:0)];
                F sums[4]={};
                for(int j=0;j<width;j++)sums[j&3]+=features[j]*(a.w[j]+b.w[j]+d.w[j]+e.w[j]+((mode&8)?f.w[j]+g.w[j]+h.w[j]:0.f));
                F s=(sums[0]+sums[2])+(sums[1]+sums[3]);
                F p=sigmoid[clamp(4096+int(s*320.f),0,8192)];
                int y=c.bit((value>>q)&1,clamp(U(p*65536+0.5f),1u,65535u));
                F gradient=(F(y)-p)*rate*0.0001f;
                if(mode&16)gradient*=t>300000?0.5f:t<60000?2.f:1.f;
                
                for(int j=0;j<width;j++){
                    F delta=gradient*features[j];
                    a.w[j]+=delta;b.w[j]+=delta;d.w[j]+=delta;e.w[j]+=delta;if(mode&8){ f.w[j]+=delta;g.w[j]+=delta;h.w[j]+=delta; }
                }
                for(int j=0;j<nfeatures;j++){
                    cells[j][sub-1]=step[y][state[j]];
                    if(true){
                        F &v=calibration[j][state[j]];
                        F pred=sigmoid[clamp(4096+int(features[j]*320),0,8192)];
                        auto err=F(y)-pred;
                        v+=err*((mode&1)?0.004f:0.022f);
                        if(mode&2)secondary[j][q+(match?8:0)][state[j]]+=err*0.021f;
                    }
                }
                if(match && y!=int((target>>q)&1))match=0;
                sub=sub*2+y;prefix=prefix*2+y;
            }
            B x=prefix&255;
            if(c.decode)fputc(x,out);
            if(match){match=min(match+1,4095u);ptr++;}
            ring[t&ringmask]=x;
            for(int j=15;j>=1;j--)hist[j]=hist[j-1]*313+1+x;
            int type=cl(x);
            if(mode&64)for(int j=8;j>=1;j--)folded[j]=folded[j-1]*317+(type<=2?(x|32):type==3?'0':x);
            if(type<=3 || type==5)word=word*317+(x|32);
            else if(word){w3=w2;w2=w1;w1=word;word=0;}
            classes=classes*16+type;prev3=prev2;prev2=prev;prev=x;
            position=x=='\n'?0:position+1;
        }
        c.finish();
    }
};
int main(int argc,char** argv){
    auto start=chrono::steady_clock::now();
    check(argc>=4);
    bool rd=argv[1][0]=='d';
    FILE *in=fopen(argv[2],"rb"),*out=fopen(argv[3],"wb");
    check(in && out);
    U v[4];
    if(rd)check(fread(v,sizeof(U),4,in)==4);
    else{
        check(argc>=9);
        fseek(in,atoi(argv[4]),SEEK_SET);
        for(int j=0;j<4;j++)v[j]=atoi(argv[j+5]);
        fwrite(v,sizeof(U),4,out);
    }
    check(v[1]>=12&&v[1]<=24&&v[2]<128&&v[3]<100);
    Code c(rd?in:out,rd);
    auto model=new Orbit(v[1],v[2],v[3]);
    model->run(rd?out:in,c,v[0]);
    fprintf(stderr,"%u %u %u %u %ld %.3f\n",v[0],v[1],v[2],v[3],ftell(out),chrono::duration<double>(chrono::steady_clock::now()-start).count());
    fclose(in);fclose(out);delete model;
}
