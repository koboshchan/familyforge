// Experimental differential port. Python remains the authoritative checker.
#include <mpfr.h>
#include <gmp.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <regex>
#include <sstream>
#include <string>
#include <vector>
#include <omp.h>
using namespace std;
thread_local int prec=203;
struct F {
 mpfr_t v;
 F(){mpfr_init2(v,prec);mpfr_set_zero(v,0);}
 F(int a):F(){mpfr_set_si(v,a,MPFR_RNDN);}
 F(string s):F(){if(mpfr_set_str(v,s.c_str(),10,MPFR_RNDN))throw runtime_error("decimal");}
 F(const F&o):F(){mpfr_set(v,o.v,MPFR_RNDN);}
 F(F&&o):F(){mpfr_swap(v,o.v);}
 F&operator=(const F&o){mpfr_set(v,o.v,MPFR_RNDN);return *this;}
 ~F(){mpfr_clear(v);}
 double d()const{return mpfr_get_d(v,MPFR_RNDN);}
};
#define OP(sym,fn) F operator sym(const F&a,const F&b){F r;fn(r.v,a.v,b.v,MPFR_RNDN);return r;}
OP(+,mpfr_add) OP(-,mpfr_sub) OP(*,mpfr_mul)
bool operator<(const F&a,const F&b){return mpfr_less_p(a.v,b.v);}
F operator-(const F&a){F r;mpfr_neg(r.v,a.v,MPFR_RNDN);return r;}
F sn(const F&a){F r;mpfr_sin(r.v,a.v,MPFR_RNDN);return r;}
F cs(const F&a){F r;mpfr_cos(r.v,a.v,MPFR_RNDN);return r;}
struct I {
 F lo,hi;
 I(){}
 I(string s){mpfr_set_str(lo.v,s.c_str(),10,MPFR_RNDD);mpfr_set_str(hi.v,s.c_str(),10,MPFR_RNDU);}
 I(int x):I(to_string(x)){}
};
I operator+(const I&a,const I&b){I r;mpfr_add(r.lo.v,a.lo.v,b.lo.v,MPFR_RNDD);mpfr_add(r.hi.v,a.hi.v,b.hi.v,MPFR_RNDU);return r;}
I operator-(const I&a,const I&b){I r;mpfr_sub(r.lo.v,a.lo.v,b.hi.v,MPFR_RNDD);mpfr_sub(r.hi.v,a.hi.v,b.lo.v,MPFR_RNDU);return r;}
I operator-(const I&a){I r;mpfr_neg(r.lo.v,a.hi.v,MPFR_RNDD);mpfr_neg(r.hi.v,a.lo.v,MPFR_RNDU);return r;}
I operator*(const I&a,const I&b){
 I r;F l,h;bool first=true;
 for(auto x:{a.lo.v,a.hi.v})for(auto y:{b.lo.v,b.hi.v}){
  mpfr_mul(l.v,x,y,MPFR_RNDD);mpfr_mul(h.v,x,y,MPFR_RNDU);
  if(first||l<r.lo)r.lo=l;if(first||r.hi<h)r.hi=h;first=false;
 }return r;
}
I imin(const I&a,const I&b){I r;r.lo=min(a.lo,b.lo);r.hi=min(a.hi,b.hi);return r;}
I imax(const I&a,const I&b){I r;r.lo=max(a.lo,b.lo);r.hi=max(a.hi,b.hi);return r;}
// mpmath's interval trig deliberately widens at working precision +20.
// Compute its endpoint trig at that precision, then apply the same relative
// perturbation 1 +/- 2^(-prec-10), directed rounding, and unit clamp.
// MPFR transcendental rounding is independently tested, not assumed universal.
pair<I,I> trig(const I&a){
 if(mpfr_zero_p(a.lo.v)&&mpfr_zero_p(a.hi.v))return {I(1),I(0)};
 int p=prec;prec=p+20;
 F al,ah;mpfr_set(al.v,a.lo.v,MPFR_RNDN);mpfr_set(ah.v,a.hi.v,MPFR_RNDN);
 F cl=cs(al),ch=cs(ah),sl=sn(al),sh=sn(ah);
 F cmin=min(cl,ch),cmax=max(cl,ch),smin=min(sl,sh),smax=max(sl,sh);
 // Angles have at most 100 radians and decimal interval widths are tiny.
 // Detect critical points using high precision pi rather than double.
 F pi;mpfr_const_pi(pi.v,MPFR_RNDN);F halfpi;mpfr_div_ui(halfpi.v,pi.v,2,MPFR_RNDN);
 F ql,qh;mpfr_div(ql.v,al.v,halfpi.v,MPFR_RNDD);mpfr_div(qh.v,ah.v,halfpi.v,MPFR_RNDU);
 long l=mpfr_get_si(ql.v,MPFR_RNDD),h=mpfr_get_si(qh.v,MPFR_RNDD);
 for(long k=l+1;k<=h;k++){int z=((k%4)+4)%4;if(z==0)cmax=F(1);if(z==2)cmin=F(-1);if(z==1)smax=F(1);if(z==3)smin=F(-1);}
 // Preserve high precision inputs while changing output operation precision.
 auto finish=[&](const F&v,bool upper){
  F scale(1),eps(1),tmp;mpfr_mul_2si(eps.v,eps.v,-p-10,MPFR_RNDN);
  bool neg=mpfr_sgn(v.v)<0;
  if(neg==!upper)mpfr_add(scale.v,scale.v,eps.v,MPFR_RNDN);
  else mpfr_sub(scale.v,scale.v,eps.v,MPFR_RNDN);
  // Return at target precision directly (avoid double rounding).
  prec=p;F out;mpfr_mul(out.v,v.v,scale.v,upper?MPFR_RNDU:MPFR_RNDD);prec=p+20;
  if(mpfr_cmp_si(out.v,1)>0)mpfr_set_si(out.v,1,MPFR_RNDN);
  if(mpfr_cmp_si(out.v,-1)<0)mpfr_set_si(out.v,-1,MPFR_RNDN);
  return out;
 };
 F clo=finish(cmin,false),chi=finish(cmax,true),slo=finish(smin,false),shi=finish(smax,true);
 prec=p;I c,s;c.lo=clo;c.hi=chi;s.lo=slo;s.hi=shi;return {c,s};
}
template<class T>using Pt=pair<T,T>;
template<class T>array<Pt<T>,4> corners(T x,T y,T c,T s){
 T h=T(string("0.5"));
 T dx1=h*c-h*s,dy1=h*s+h*c,dx2=-h*c-h*s,dy2=-h*s+h*c;
 return {{{x+dx1,y+dy1},{x+dx2,y+dy2},{x-dx1,y-dy1},{x-dx2,y-dy2}}};
}
// double overload uses the exact operation order of the Python checker.
array<Pt<double>,4> dcorners(double x,double y,double a){
 double c=cos(a),s=sin(a),dx1=.5*c-.5*s,dy1=.5*s+.5*c,dx2=-.5*c-.5*s,dy2=-.5*s+.5*c;
 return {{{x+dx1,y+dy1},{x+dx2,y+dy2},{x-dx1,y-dy1},{x-dx2,y-dy2}}};
}
struct Row{string id,x,y,a;};
struct Task{int n;vector<Row> rows;};
struct Result{int n;double score;string L,reason;};

#include "unicode_tables.h"
vector<uint32_t> decode(const string&s){
 vector<uint32_t>v;
 for(size_t i=0;i<s.size();){
  uint32_t c=(unsigned char)s[i++];int k=0;
  if(c>=240){c&=7;k=3;}else if(c>=224){c&=15;k=2;}else if(c>=192){c&=31;k=1;}
  while(k--){if(i>=s.size())throw runtime_error("bad UTF8");c=(c<<6)|((unsigned char)s[i++]&63);}
  v.push_back(c);
 }return v;
}
string encode(uint32_t c){
 string s;if(c<128)s+=char(c);
 else if(c<2048){s+=char(192|(c>>6));s+=char(128|(c&63));}
 else if(c<65536){s+=char(224|(c>>12));s+=char(128|((c>>6)&63));s+=char(128|(c&63));}
 else{s+=char(240|(c>>18));s+=char(128|((c>>12)&63));s+=char(128|((c>>6)&63));s+=char(128|(c&63));}return s;
}
template<size_t N>bool inranges(uint32_t c,const uint32_t(&ranges)[N][2]){
 size_t lo=0,hi=N;while(lo<hi){size_t m=(lo+hi)/2;if(ranges[m][1]<c)lo=m+1;else hi=m;}return lo<N&&ranges[lo][0]<=c;
}
string trim(string s){
 auto v=decode(s);size_t b=0,e=v.size();while(b<e&&inranges(v[b],spaces))b++;while(e>b&&inranges(v[e-1],spaces))e--;
 string r;for(size_t i=b;i<e;i++)r+=encode(v[i]);return r;
}
string numeric_ascii(string s){
 string r;for(auto c:decode(s)){for(auto start:digit_starts)if(c>=start&&c<start+10){c='0'+c-start;break;}r+=encode(c);}return r;
}
string pyrepr(string s){
 char quote=s.find('\'')!=string::npos&&s.find('"')==string::npos?'"':'\'';
 string r(1,quote);
 for(auto c:decode(s)){
  if(c==uint32_t(quote)||c=='\\'){r+='\\';r+=char(c);}
  else if(c=='\n')r+="\\n";else if(c=='\r')r+="\\r";else if(c=='\t')r+="\\t";
  else if(inranges(c,nonprint)){ostringstream o;o<<'\\'<<(c<=255?'x':c<=65535?'u':'U')<<hex<<setfill('0')<<setw(c<=255?2:c<=65535?4:8)<<c;r+=o.str();}
  else r+=encode(c);
 }return r+quote;
}
string decimal(string s){
 s=trim(s);auto chars=decode(s);string normalized=numeric_ascii(s);
 static const regex rx(R"(^[+-]?([0-9]+\.?[0-9]*|\.[0-9]+)([eE][+-]?[0-9]+)?$)");
 if(chars.size()>100||!regex_match(normalized,rx)){
  string shown;if(chars.size()<=40)shown=s;else{for(size_t i=0;i<40;i++)shown+=encode(chars[i]);shown+="...";}
  throw runtime_error("not a decimal number: "+pyrepr(shown));
 }return normalized;
}
double parse_double(string s){
 string orig=trim(s);s=decimal(s);char *end;double d=strtod(s.c_str(),&end);
 if(!isfinite(d))throw runtime_error("value out of range for a double: "+pyrepr(orig));return d;
}
bool pint(string s,string&v){
 s=numeric_ascii(trim(s));static const regex rx(R"(^[+-]?[0-9](_?[0-9])*$)");
 if(!regex_match(s,rx))return false;s.erase(remove(s.begin(),s.end(),'_'),s.end());
 if(s[0]=='+')s.erase(0,1);
 mpz_t z;mpz_init(z);if(mpz_set_str(z,s.c_str(),10)){mpz_clear(z);return false;}
 char*str=mpz_get_str(nullptr,10,z);v=str;void(*freefn)(void*,size_t);mp_get_memory_functions(nullptr,nullptr,&freefn);freefn(str,strlen(str)+1);mpz_clear(z);return true;
}
struct Sq{Row r;double a;array<Pt<double>,4> c;array<double,4> box;};
struct ISq{array<Pt<I>,4> c;I co,si;};
ISq isquare(const Row&r){I x(r.x),y(r.y),a(r.a);auto[c,s]=trig(a);return {corners(x,y,c,s),c,s};}
int interval_sat(const ISq&a,const ISq&b){
 array<Pt<I>,4> axes={{{a.co,a.si},{-a.si,a.co},{b.co,b.si},{-b.si,b.co}}};
 bool undec=false;
 for(auto&[ax,ay]:axes){
  I min1,max1,min2,max2;
  for(int k=0;k<4;k++){
   I p=ax*a.c[k].first+ay*a.c[k].second,q=ax*b.c[k].first+ay*b.c[k].second;
   if(k==0){min1=max1=p;min2=max2=q;}else{min1=imin(min1,p);max1=imax(max1,p);min2=imin(min2,q);max2=imax(max2,q);}
  }
  I o=imin(max1,max2)-imax(min1,min2);
  if(mpfr_sgn(o.hi.v)<=0)return 1;
  if(mpfr_sgn(o.lo.v)<=0)undec=true;
 }return undec?0:-1;
}
int float_sat(const Sq&a,const Sq&b){
 array<Pt<double>,4> axes={{{cos(a.a),sin(a.a)},{-sin(a.a),cos(a.a)},{cos(b.a),sin(b.a)},{-sin(b.a),cos(b.a)}}};
 double mo=numeric_limits<double>::infinity();
 for(auto[ax,ay]:axes){
  double l1=INFINITY,h1=-INFINITY,l2=INFINITY,h2=-INFINITY;
  for(int k=0;k<4;k++){
   double p=ax*a.c[k].first+ay*a.c[k].second,q=ax*b.c[k].first+ay*b.c[k].second;
   l1=min(l1,p);h1=max(h1,p);l2=min(l2,q);h2=max(h2,q);
  }
  double o=min(h1,h2)-max(l1,l2);if(o< -1e-8)return 1;mo=min(mo,o);
 }return mo>1e-8?-1:0;
}
string detail(const F&L){
 // Exact rational scaling then ties-to-even integer rounding, as Fraction does.
 mpq_t q;mpq_init(q);mpfr_get_q(q,L.v);
 mpz_t pow,num,quo,rem,twice;mpz_inits(pow,num,quo,rem,twice,nullptr);mpz_ui_pow_ui(pow,10,50);
 mpz_mul(num,mpq_numref(q),pow);bool neg=mpz_sgn(num)<0;mpz_abs(num,num);
 mpz_fdiv_qr(quo,rem,num,mpq_denref(q));mpz_mul_ui(twice,rem,2);
 int cmp=mpz_cmp(twice,mpq_denref(q));if(cmp>0||(cmp==0&&mpz_odd_p(quo)))mpz_add_ui(quo,quo,1);
 char*str=mpz_get_str(nullptr,10,quo);string s(str);void(*freefn)(void*,size_t);mp_get_memory_functions(nullptr,nullptr,&freefn);freefn(str,strlen(str)+1);
 if(s.size()<51)s=string(51-s.size(),'0')+s;s.insert(s.size()-50,".");if(neg&&mpz_sgn(quo))s="-"+s;
 mpz_clears(pow,num,quo,rem,twice,nullptr);mpq_clear(q);return s;
}
Result evaluate(const Task&t){
 int n=t.n;double root=sqrt(double(n));Result out{n,ceil(root)/root-1,"",""};auto bad=[&](string why){out.reason=why;return out;};
 if(t.rows.size()!=size_t(n))return bad("n="+to_string(n)+": expected "+to_string(n)+" rows, got "+to_string(t.rows.size()));
 vector<Row> rows(n);vector<string> ids;
 for(auto&r:t.rows){
  string sid;if(!pint(r.id,sid))return bad("n="+to_string(n)+": invalid square_id: "+pyrepr(r.id));
  ids.push_back(sid);
  if(sid.size()<5&&sid[0]!='-'){int id=stoi(sid);if(id<n)rows[id]=r;}
 }
 auto lessint=[](const string&a,const string&b){
  bool na=a[0]=='-',nb=b[0]=='-';if(na!=nb)return na;
  if(a.size()!=b.size())return na?a.size()>b.size():a.size()<b.size();return na?a>b:a<b;
 };
 auto unique=ids;sort(unique.begin(),unique.end(),lessint);unique.erase(std::unique(unique.begin(),unique.end()),unique.end());
 bool valid=unique.size()==size_t(n);for(int i=0;valid&&i<n;i++)valid=unique[i]==to_string(i);
 if(!valid){ostringstream s;s<<"n="<<n<<": square_ids should be 0.."<<n-1<<", got [";for(size_t i=0;i<unique.size();i++){if(i)s<<", ";s<<unique[i];}return bad(s.str()+"]");}
 for(int i=0;i<n;i++){
  Row&r=rows[i];r.x=trim(r.x);r.y=trim(r.y);r.a=trim(r.a);
  double x,y,a;
  try{x=parse_double(r.x);y=parse_double(r.y);a=parse_double(r.a);}
  catch(exception&e){return bad("n="+to_string(n)+", square "+to_string(i)+": cannot parse coordinates: "+e.what());}
  if(abs(x)>1e4||abs(y)>1e4)return bad("n="+to_string(n)+", square "+to_string(i)+": coordinate out of bounds (|x|, |y| must be <= 10000)");
  if(abs(a)>100)return bad("n="+to_string(n)+", square "+to_string(i)+": angle out of bounds (|angle| must be <= 100 radians)");
  r.x=numeric_ascii(r.x);r.y=numeric_ascii(r.y);r.a=numeric_ascii(r.a);
 }
 // _build_squares does translation and angle modulo at the ambient 53-bit
 // context, although each decimal is first parsed at 203 bits.
 prec=203;F x0(rows[0].x),y0(rows[0].y);
 prec=53;F pi;mpfr_const_pi(pi.v,MPFR_RNDN);F two(2),twopi=two*pi;
 vector<Sq>squares;
 for(auto&r:rows){
  prec=203;F x(r.x),y(r.y),a(r.a);prec=53;F dx=x-x0,dy=y-y0,ar;
  mpfr_fmod(ar.v,a.v,twopi.v,MPFR_RNDN);
  // Python modulo is floor-based. Compute negative cases at sufficient
  // precision before the one final 53-bit rounding, not fmod then add.
  if(mpfr_sgn(a.v)<0&&!mpfr_zero_p(ar.v)){prec=203+64;F rem;mpfr_fmod(rem.v,a.v,twopi.v,MPFR_RNDN);F z=rem+twopi;prec=53;mpfr_set(ar.v,z.v,MPFR_RNDN);}
  Sq sq;sq.r=r;sq.a=ar.d();sq.c=dcorners(dx.d(),dy.d(),sq.a);
  double lx=INFINITY,ly=INFINITY,hx=-INFINITY,hy=-INFINITY;
  for(auto[cx,cy]:sq.c){lx=min(lx,cx);ly=min(ly,cy);hx=max(hx,cx);hy=max(hy,cy);}
  sq.box={lx-1e-7,ly-1e-7,hx+1e-7,hy+1e-7};squares.push_back(sq);
 }
 prec=203;F xmin,xmax,ymin,ymax;bool first=true;
 for(auto&r:rows){F x(r.x),y(r.y),a(r.a);auto c=corners(x-x0,y-y0,cs(a),sn(a));
  for(auto&[cx,cy]:c){if(first){xmin=xmax=cx;ymin=ymax=cy;first=false;}else{xmin=min(xmin,cx);xmax=max(xmax,cx);ymin=min(ymin,cy);ymax=max(ymax,cy);}}
 }
 F L=max(xmax-xmin,ymax-ymin);
 vector<int>order(n);for(int i=0;i<n;i++)order[i]=i;
 stable_sort(order.begin(),order.end(),[&](int a,int b){return squares[a].box[0]<squares[b].box[0];});
 vector<pair<int,int>>undec;
 for(int ii=0;ii<n;ii++)for(int jj=ii+1;jj<n;jj++){
  int i=order[ii],j=order[jj];auto&a=squares[i].box;auto&b=squares[j].box;
  if(b[0]>a[2])break;if(a[2]<b[0]||b[2]<a[0]||a[3]<b[1]||b[3]<a[1])continue;
  int lo=min(i,j),hi=max(i,j),r=float_sat(squares[lo],squares[hi]);
  if(r<0)return bad("infeasible: Squares "+to_string(lo)+" and "+to_string(hi)+" overlap (float check)");
  if(r==0)undec.push_back({lo,hi});
 }
 if(!undec.empty()){
  bool accepted=false;
  for(int p:{169,336,668,1664}){
   prec=p;vector<ISq>ivals(n);vector<bool>built(n);bool undecided=false;
   for(auto[i,j]:undec){
    if(!built[i]){ivals[i]=isquare(rows[i]);built[i]=true;}
    if(!built[j]){ivals[j]=isquare(rows[j]);built[j]=true;}
    int r=interval_sat(ivals[i],ivals[j]);
    if(r<0)return bad("infeasible: Squares overlap (certified)");
    if(r==0)undecided=true;
   }
   if(!undecided){accepted=true;break;}
  }
  if(!accepted)return bad("infeasible: Overlap undecidable at max precision");
 }
 if(L.d()<root-1e-7){ostringstream s;s<<fixed<<setprecision(6)<<"infeasible: L="<<L.d()<<" is below area lower bound sqrt("<<n<<")="<<root;return bad(s.str());}
 out.score=max(0.0,L.d()/root-1.0);out.L=detail(L);out.reason="ok";return out;
}
uint32_t readu(){uint32_t x;if(!cin.read(reinterpret_cast<char*>(&x),4))throw runtime_error("truncated wire input");return x;}
string reads(){uint32_t n=readu();if(n>1000000)throw runtime_error("oversized wire field");string s(n,'\0');if(!cin.read(s.data(),n))throw runtime_error("truncated wire string");return s;}
void writeu(uint32_t x){cout.write(reinterpret_cast<char*>(&x),4);}
void writes(string s){writeu(s.size());cout.write(s.data(),s.size());}
int main(int argc,char**argv){
 try{
  int threads=argc>1?stoi(argv[1]):omp_get_max_threads();if(threads<1||threads>256)throw runtime_error("bad thread count");
  uint32_t count=readu();if(count>100000)throw runtime_error("too many groups");vector<Task>tasks(count);
  for(auto&t:tasks){t.n=readu();uint32_t nr=readu();if(t.n<1||t.n>1000||nr>2000)throw runtime_error("bad group envelope");t.rows.resize(nr);for(auto&r:t.rows){r.id=reads();r.x=reads();r.y=reads();r.a=reads();}}
  vector<Result>res(count);
  #pragma omp parallel for schedule(dynamic,1) num_threads(threads)
  for(size_t i=0;i<count;i++){try{res[i]=evaluate(tasks[i]);}catch(exception&e){int n=tasks[i].n;res[i]={n,ceil(sqrt(double(n)))/sqrt(double(n))-1,"",string("worker error: ")+e.what()};}}
  writeu(count);for(auto&r:res){writeu(r.n);cout.write(reinterpret_cast<char*>(&r.score),8);writes(r.L);writes(r.reason);}
 }catch(exception&e){cerr<<e.what()<<"\n";return 2;}
}
