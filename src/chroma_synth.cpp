#include "halide_onnx/chroma_critic.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <stdexcept>
#include <string>
#include <sstream>

namespace halide_onnx {
namespace {
using V = std::array<double,3>;
using M = std::array<V,3>;
constexpr M lms{{{1688./4096,2146./4096,262./4096},{683./4096,2951./4096,462./4096},{99./4096,309./4096,3688./4096}}};
constexpr M ict{{{.5,.5,0},{6610./4096,-13613./4096,7003./4096},{17933./4096,-17390./4096,-543./4096}}};
M inverse(M a) {
    M b{{{1,0,0},{0,1,0},{0,0,1}}};
    for(int i=0;i<3;++i) {
        int p=i; for(int j=i+1;j<3;++j) if(std::abs(a[j][i])>std::abs(a[p][i])) p=j;
        std::swap(a[i],a[p]); std::swap(b[i],b[p]);
        double d=a[i][i]; if(d==0) throw std::runtime_error("singular matrix");
        for(int k=0;k<3;++k) {a[i][k]/=d;b[i][k]/=d;}
        for(int j=0;j<3;++j) if(j!=i) {d=a[j][i];for(int k=0;k<3;++k){a[j][k]-=d*a[i][k];b[j][k]-=d*b[i][k];}}
    }
    return b;
}
V multiply(const M& a,V v) {V r{};for(int i=0;i<3;++i)for(int j=0;j<3;++j)r[i]+=a[i][j]*v[j];return r;}
double pq(double x) {double y=std::pow(x/10000,2610./16384);return std::pow((3424./4096+2413./128*y)/(1+2392./128*y),2523./32);}
double max_error=0;
Rgb rgb(Chroma2 c, std::size_t& clipped) {
    static const M a=inverse(ict), b=inverse(lms);
    V v=multiply(a,{pq(20),c.ct,c.cp});
    for(double& x:v) {double t=std::pow(x,32./2523);double y=(t-3424./4096)/(2413./128-2392./128*t);if(y < -1e-14)throw std::runtime_error("PQ domain");x=10000*std::pow(std::max(0.,y),16384./2610);}
    v=multiply(b,v);for(double x:v)if(!std::isfinite(x))throw std::runtime_error("invalid RGB");
    auto r=ictcp_descriptor({v[0],v[1],v[2]});double e=std::max(std::abs(r.ct-c.ct),std::abs(r.cp-c.cp));max_error=std::max(max_error,e);if(e>1e-9)throw std::runtime_error("round trip");
    bool clamp=false;for(double& x:v){clamp|=x<0||x>100;x=std::clamp(x,0.,100.);}clipped+=clamp;return {v[0],v[1],v[2]};
}
CriticConfig config(double lambda=1,double mu=0,double radius=1) {
    CriticConfig c;c.hcal=lms;c.profiles={{100,2,10,0,0,90}};c.chroma_scale=.05;c.reliability_threshold=.01;c.log_regularizer=.01;c.disc_radius=radius;c.band_masking={lambda,mu};c.roundoff_u=std::ldexp(1.,-53);c.roundoff_eta=1e-12;c.tail_absolute=c.tail_chord=.01;c.tail_angle=.1;return c;
}
const char* reason(Unavailable r) {static const char* names[]={"none","missing_config","unsupported_profile","invalid_background","invalid_descriptor","invalid_region","insufficient_coverage","invalid_regularizer","invalid_radius","no_reliable_pairs"};return names[static_cast<int>(r)];}
void value(std::ostream& o,const char* key,Avail<double> a) {o<<'"'<<key<<"\":";if(a.available()){if(!std::isfinite(*a.value))throw std::runtime_error("nonfinite evidence");o<<*a.value;}else o<<"null";o<<",\""<<key<<"_reason\":\""<<reason(a.reason)<<"\",";}
void region(std::ostream& o,const RegionEvidence& r) {
    o<<'{';value(o,"visibility_mean",r.visibility.masked_response_mean);value(o,"visibility_peak",r.visibility.masked_response_peak);value(o,"exceedance",r.visibility.exceedance_fraction);value(o,"margin",r.visibility.margin);
    value(o,"radial_signed",r.radial.signed_mean);value(o,"radial_positive",r.radial.positive_mean);value(o,"radial_visible_positive",r.radial.visible_positive_mean);value(o,"radial_log",r.radial.regularized_log_mean);
    value(o,"hue_chord",r.hue.chord_mean);value(o,"hue_visible_chord",r.hue.visible_chord_mean);value(o,"reliable_angle",r.hue.reliable_abs_angle_mean);value(o,"absolute",r.hue.absolute_difference_mean);
    value(o,"chord_tail_fraction",r.hue.chord_tail.fraction);value(o,"chord_tail_excess",r.hue.chord_tail.excess);value(o,"angle_tail_fraction",r.hue.reliable_angle_tail.fraction);value(o,"angle_tail_excess",r.hue.reliable_angle_tail.excess);value(o,"absolute_tail_fraction",r.hue.absolute_difference_tail.fraction);value(o,"absolute_tail_excess",r.hue.absolute_difference_tail.excess);
    const auto& p=r.hue.populations;value(o,"both_neutral",p.both_neutral);value(o,"new_chroma",p.new_chroma);value(o,"lost_chroma",p.lost_chroma);value(o,"persistent_chroma",p.persistent_chroma);value(o,"reference_near_neutral",p.reference_near_neutral);value(o,"candidate_near_neutral",p.candidate_near_neutral);value(o,"angle_reliable",p.angle_reliable);value(o,"angle_excluded",p.angle_excluded);value(o,"coverage",r.coverage);
    static const char* statuses[]={"all_subthreshold","all_suprathreshold","uncertain","unavailable"};o<<"\"profile_set_status\":\""<<statuses[static_cast<int>(r.visibility.profile_set_status)]<<"\",\"profile_response_peaks\":[";for(std::size_t i=0;i<r.visibility.profile_response_peaks.size();++i){if(i)o<<',';auto a=r.visibility.profile_response_peaks[i];o<<'{';value(o,"peak",a);o<<"\"profile\":"<<i<<'}';}o<<"]}";
}
struct Sample {int family;double cs,g,theta,delta,m,lambda,mu,r;bool textured;};
int run(const std::filesystem::path& dir) {
    std::filesystem::create_directories(dir);
    std::ofstream out(dir/"stimuli.jsonl"), pred(dir/"predictions.json");out.exceptions(std::ios::badbit|std::ios::failbit);pred.exceptions(std::ios::badbit|std::ios::failbit);out<<std::setprecision(17);pred<<std::setprecision(17);
    std::vector<Sample> samples;
    for(bool t:{false,true}) {
        for(double c:{.02,.05,.1})for(double g:{.5,.8,1.,1.2,1.5,2.,3.})for(double l:{1.,4.})samples.push_back({1,c,g,0,0,c,l,0,1,t});
        for(double c:{.02,.05,.1})for(double a:{0.,5.,10.,30.,60.,90.,180.})samples.push_back({2,c,1,a,0,c,1,0,1,t});
        for(double g:{.8,1.5})for(double a:{10.,60.})samples.push_back({3,.05,g,a,0,.05,1,0,1,t});
        for(double d:{.001,.005,.01,.02})for(double r:{.5,1.,2.})samples.push_back({4,0,1,0,d,.01,1,0,r,t});
        for(double m:{0.,.01,.05,.1})for(double l:{0.,1.,4.})samples.push_back({5,.05,1.2,0,0,m,l,0,1,t});
        for(double c:{.01,.05,.1,.2})for(double mu:{0.,1.,4.})samples.push_back({6,c,1.2,0,0,.01,1,mu,1,t});
    }
    for(double c:{.02,.05}){samples.push_back({7,0,1,0,c,0,1,0,1,false});samples.push_back({7,c,0,0,0,0,1,0,1,false});}
    for(double c:{.005,.009,.01,.011,.02})samples.push_back({8,c,1,10,0,0,1,0,1,false});
    std::array<int,9> counts{};std::array<bool,6> pass{true,true,true,true,true,true};std::array<double,6> worst{};std::array<std::string,6> ids;std::size_t total_clipped=0;
    std::ostringstream diagnostic;diagnostic<<std::setprecision(17);bool diagnostic_first=true;
    pred<<"{\"config_version\":\"synth-v1\",\"measurements\":[";bool first=true;
    auto measurement=[&](int p,std::size_t id,double measured,double expected,double tolerance,bool ok){pass[p-1]=pass[p-1]&&ok;worst[p-1]=std::max(worst[p-1],std::abs(measured-expected));if(!ids[p-1].empty())ids[p-1]+=",";ids[p-1]+=std::to_string(id);if(!first)pred<<',';first=false;pred<<"{\"test\":\"P"<<p<<"\",\"stimulus\":"<<id<<",\"measured\":"<<measured<<",\"expected\":"<<expected<<",\"tolerance\":"<<tolerance<<",\"pass\":"<<(ok?"true":"false")<<'}';};
    for(std::size_t id=0;id<samples.size();++id) {
        auto s=samples[id];++counts[s.family];std::vector<Rgb> ref(4096),cand(4096);std::size_t clipped=0;double a=s.theta*std::numbers::pi/180;
        double radial=0,chord=0,gain=0;std::size_t gain_count=0;
        for(int y=0;y<64;++y)for(int x=0;x<64;++x){double c=s.cs+(s.textured?s.m*std::sin(4*std::numbers::pi*x/64):0);Chroma2 u{c,0},v{s.g*c*std::cos(a)+s.delta,s.g*c*std::sin(a)};auto before=clipped;ref[y*64+x]=rgb(u,clipped);cand[y*64+x]=rgb(v,clipped);auto ru=ictcp_descriptor(ref[y*64+x]),rv=ictcp_descriptor(cand[y*64+x]);radial+=radial_growth(ru,rv);chord+=hue_chord(ru,rv);if(before==clipped&&chroma_norm(ru)>.01){gain+=chroma_norm(rv)/chroma_norm(ru);++gain_count;}}
        auto cfg=config(s.lambda,s.mu,s.r);auto ev=evaluate_critic(cfg,ref,cand,{});double peak=ev.global.visibility.masked_response_peak.value.value();total_clipped+=clipped;
        out<<"{\"id\":"<<id<<",\"family\":\"F"<<s.family<<"\",\"background\":\""<<(s.textured?"textured":"smooth")<<"\",\"config_version\":\"synth-v1\",\"mode\":\"source_appearance\",\"params\":{\"Cs\":"<<s.cs<<",\"g\":"<<s.g<<",\"theta_deg\":"<<s.theta<<",\"delta\":"<<s.delta<<",\"m\":"<<s.m<<"},\"config\":{\"hcal\":[[1688,2146,262],[683,2951,462],[99,309,3688]],\"hcal_divisor\":4096,\"profiles\":[{\"L\":100,\"f\":2,\"A\":10,\"omega\":0,\"e\":0,\"phi\":90}],\"chroma_scale\":0.05,\"reliability_threshold\":0.01,\"log_regularizer\":0.01,\"disc_radius\":"<<s.r<<",\"band_masking\":{\"lambda\":"<<s.lambda<<",\"mu\":"<<s.mu<<"},\"coarse_masking\":{\"lambda\":0,\"mu\":0},\"C_star_requested\":0.05,\"C_star_effective\":0.05,\"roundoff_u\":"<<cfg.roundoff_u<<",\"roundoff_eta\":1e-12,\"coverage_min\":0,\"tails\":[0.01,0.01,0.1],\"skin_weights\":[]},\"generation\":{\"intensity_nits\":20,\"width\":64,\"height\":64,\"field_width_deg\":1,\"texture_cpd\":2},\"clamping_fraction\":"<<double(clipped)/8192<<",\"global\":";region(out,ev.global);out<<",\"realized\":{\"radial_mean\":"<<radial/4096<<",\"hue_chord_mean\":"<<chord/4096<<",";value(out,"gain_ratio_mean",gain_count?Avail<double>::ok(gain/gain_count):Avail<double>::no(Unavailable::no_reliable_pairs));out<<"\"unclamped_reliable_pairs\":"<<gain_count<<",\"gain_coverage\":"<<double(gain_count)/4096<<",\"clamped\":"<<(clipped?"true":"false")<<"}";out<<",\"skin\":";region(out,ev.skin);out<<"}\n";
        if(s.family==1){Chroma2 u{s.cs,0},v{s.g*s.cs,0};double e=std::max(hue_chord(u,v),std::abs(radial_growth(u,v)-(s.g-1)*s.cs));measurement(1,id,e,0,1e-9*s.cs,e<=1e-9*s.cs);}
        if(s.family==2){Chroma2 u{s.cs,0},v{s.cs*std::cos(a),s.cs*std::sin(a)};double e=std::max(std::abs(radial_growth(u,v)),std::abs(hue_chord(u,v)-std::sqrt(2-2*std::cos(a))*s.cs));measurement(2,id,e,0,1e-9*s.cs,e<=1e-9*s.cs);}
        if(s.textured&&s.lambda==4&&((s.family==1&&s.cs==.1)||(s.family==5&&s.m==.1))){double target=std::abs(gain/gain_count-1)/2;measurement(3,id,peak,target,.1*target,std::abs(peak-target)<=.1*target&&(s.g!=2||peak<.5));}
        if(s.textured&&s.lambda==4&&(s.family==1||s.family==5)){auto both=cfg;both.coarse_masking={4,0};double masked=*evaluate_critic(both,ref,cand,{}).global.visibility.masked_response_peak.value;auto band=cfg;band.disc_radius=1e-60;double band_peak=*evaluate_critic(band,ref,cand,{}).global.visibility.masked_response_peak.value;band.band_masking.mu=1;double pedestal_peak=*evaluate_critic(band,ref,cand,{}).global.visibility.masked_response_peak.value;if(!diagnostic_first)diagnostic<<',';diagnostic_first=false;diagnostic<<"{\"stimulus\":"<<id<<",\"requested_gain\":"<<s.g<<",\"Cs\":"<<s.cs<<",\"texture_amplitude\":"<<s.m<<",\"frozen_peak\":"<<peak<<",\"both_paths_masked_peak\":"<<masked<<",\"realized_target\":"<<std::abs(gain/gain_count-1)/2<<",\"band_only_peak_approx\":"<<band_peak<<",\"band_mu1_peak\":"<<pedestal_peak<<",\"band_mu_diagnostic\":1,\"band_only_disc_radius\":1e-60,\"coarse_peak_when_frozen_exceeds_band\":";if(peak>band_peak)diagnostic<<peak;else diagnostic<<"null";diagnostic<<'}';}
        if(s.family==4&&!s.textured)measurement(5,id,peak,0,0,peak>0);
        if(s.family==1||s.family==5){auto c0=config(0);auto c1=config(1);double p0=*evaluate_critic(c0,ref,cand,{}).global.visibility.masked_response_peak.value;double p1=*evaluate_critic(c1,ref,cand,{}).global.visibility.masked_response_peak.value;measurement(6,id,p1,p0,1e-9*p0,p1<=p0*(1+1e-9));}
        if(id==0){double ratios[2]{};for(int k=0;k<2;++k){for(std::size_t i=0;i<ref.size();++i){double wave=std::sin(4*std::numbers::pi*(i%64)/64);ref[i]={20+wave,20,20};cand[i]={20+wave+.01*(k+1)*wave,20,20};}double p=*evaluate_critic(config(1),ref,cand,{}).global.visibility.masked_response_peak.value;double q=*evaluate_critic(config(0),ref,cand,{}).global.visibility.masked_response_peak.value;ratios[k]=p/q;}measurement(4,samples.size(),ratios[0],ratios[1],1e-6*ratios[1],std::abs(ratios[0]-ratios[1])<=1e-6*ratios[1]);}
    }
    std::ostringstream zero_mean;zero_mean<<std::setprecision(17);bool first_zero=true;
    for(double g:{1.2,2.,3.}) {
        std::vector<Rgb> ref(4096),cand(4096);std::size_t clipped=0;V delta{};
        for(int y=0;y<64;++y)for(int x=0;x<64;++x){double c=.1*std::sin(4*std::numbers::pi*x/64);auto i=y*64+x;ref[i]=rgb({c,0},clipped);cand[i]=rgb({g*c,0},clipped);delta[0]+=(cand[i].r-ref[i].r)/4096;delta[1]+=(cand[i].g-ref[i].g)/4096;delta[2]+=(cand[i].b-ref[i].b)/4096;}
        auto cfg=config(4);double full=*evaluate_critic(cfg,ref,cand,{}).global.visibility.masked_response_peak.value;cfg.disc_radius=1e-60;double band=*evaluate_critic(cfg,ref,cand,{}).global.visibility.masked_response_peak.value;cfg.band_masking.mu=1;double pedestal=*evaluate_critic(cfg,ref,cand,{}).global.visibility.masked_response_peak.value;
        if(!first_zero)zero_mean<<',';first_zero=false;zero_mean<<"{\"gain\":"<<g<<",\"texture_amplitude\":0.1,\"full_peak\":"<<full<<",\"band_peak_small_radius\":"<<band<<",\"band_mu1_peak\":"<<pedestal<<",\"band_mu_diagnostic\":1,\"band_disc_radius\":1e-60,\"target\":"<<(g-1)/2<<",\"clamping_fraction\":"<<double(clipped)/8192<<",\"mean_rgb_delta\":["<<delta[0]<<','<<delta[1]<<','<<delta[2]<<"]}";
    }
    pred<<"],\"tests\":[";for(int p=0;p<6;++p){if(p)pred<<',';pred<<"{\"test\":\"P"<<p+1<<"\",\"verdict\":\""<<(pass[p]?"pass":"mismatch")<<"\",\"max_absolute_deviation\":"<<worst[p]<<",\"stimuli\":["<<ids[p]<<"]}";std::cout<<'P'<<p+1<<' '<<(pass[p]?"pass":"mismatch")<<" max deviation="<<worst[p]<<'\n';}pred<<"],\"p3_diagnostic\":{\"coarse_masking\":{\"lambda\":4,\"mu\":0},\"frozen_verdict_unchanged\":true,\"measurements\":["<<diagnostic.str()<<"],\"zero_mean_chroma\":["<<zero_mean.str()<<"],\"coarse_lambda_note\":\"coarse_ref=hcal(mean_RGB)-mean(hcal(RGB)) is zero by linearity apart from roundoff; coarse lambda is a dead dimension; coarse mu pedestal can attenuate. Zero mean ICtCp does not imply zero mean RGB delta through nonlinear PQ inverse.\"},\"roundtrip_max_error\":"<<max_error<<",\"clamped_pixels\":"<<total_clipped<<",\"P4_stimulus\":{\"id\":"<<samples.size()<<",\"recipe\":\"wave=sin(4*pi*x/64); reference RGB=(20+wave,20,20); delta RGB=(0.01*wave,0,0) and twice delta; 64x64\"},\"contract_gaps\":[]}\n";
    for(int f=1;f<=8;++f)std::cout<<'F'<<f<<" count="<<counts[f]<<'\n';std::cout<<"roundtrip="<<max_error<<" clipped="<<total_clipped<<'\n';return 0;
}
}
}
int main(int argc, char** argv) {
    try {
        if (argc > 2) throw std::runtime_error("usage: halide_onnx_chroma_synth [OUTPUT_DIR]");
        const auto dir = argc == 2 ? std::filesystem::path(argv[1]) :
            std::filesystem::current_path() / "cmake-build-director/chroma-synth";
        return halide_onnx::run(dir);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
