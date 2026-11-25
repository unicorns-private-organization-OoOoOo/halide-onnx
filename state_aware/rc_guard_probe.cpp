#include "HalideBuffer.h"
#include "gpu_color.h"
#include "rc_pq_p010_left.h"
#include "sa_rc_ray_guard.h"

#include <chrono>
#include <cstdint>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

using Image=Halide::Runtime::Buffer<float,3>;
using Vec=Halide::Runtime::Buffer<float,1>;

void checked(int status) {
    if (status) throw std::runtime_error("native guard status "+std::to_string(status));
}

void save(const std::string& path,Image& image) {
    checked(image.copy_to_host());
    std::ofstream stream(path,std::ios::binary);
    stream.write(reinterpret_cast<const char*>(image.data()),image.size_in_bytes());
    if (!stream) throw std::runtime_error("guard output write failed");
}

int main(int argc,char** argv) {
    try {
        const bool sequence=argc>=9 && std::string(argv[8])=="--stages";
        const int base_args=sequence?9:8;
        if (argc<base_args || argc>base_args+1) throw std::invalid_argument("usage: rc_guard_probe W H NITS_CHW.f32 OUTPUT_PREFIX TARGET_NITS ITERATIONS CHROMA_HPOS [--stages] [CHROMA_ATTENUATION]");
        const int width=std::stoi(argv[1]),height=std::stoi(argv[2]),iterations=std::stoi(argv[6]);
        const float target=std::stof(argv[5]);
        const int hpos=std::stoi(argv[7]);
        const float attenuation=argc==base_args+1?std::stof(argv[base_args]):1.0f;
        if (width<2 || height<2 || width>8192 || height>8192 || ((width|height)&1) ||
            iterations<0 || iterations>16 || !std::isfinite(target) || target<=0 || target>2000 ||
            !std::isfinite(attenuation) || attenuation<0 || attenuation>1 ||
            (hpos!=0 && hpos!=128)) throw std::invalid_argument("invalid guard arguments");
        Image input(width,height,3),ping(width,height,3),pong(width,height,3),reconstructed(width,height,3);
        std::ifstream file(argv[3],std::ios::binary|std::ios::ate);
        const auto frame_bytes=std::streamoff(input.size_in_bytes());
        const auto record_bytes=sequence?3*frame_bytes+sizeof(int64_t):frame_bytes;
        if (!file || file.tellg()<=0 || file.tellg()%record_bytes!=0 || (!sequence && file.tellg()!=frame_bytes))
            throw std::invalid_argument("invalid guard source size");
        const auto frame_count=file.tellg()/record_bytes;
        file.seekg(0);
        Vec previous(2),stats(2);
        previous.fill(0.0f);
        Halide::Runtime::Buffer<uint16_t,2> y(width,height),uv(width,height/2);
        state_aware::GpuScalePlan plan(width,height,{0,0,width,height},width,height,hpos,128);
        std::ofstream packed,report;
        if (sequence) {
            packed.open(std::string(argv[4])+".p010",std::ios::binary);
            report.open(std::string(argv[4])+".jsonl");
            if (!packed || !report) throw std::runtime_error("cannot open guard sequence output");
        }
        double last_maximum=0;
        const auto start=std::chrono::steady_clock::now();
        for (std::streamoff frame=0;frame<frame_count;++frame) {
            int64_t pts=frame;
            if (sequence) {
                file.read(reinterpret_cast<char*>(&pts),sizeof(pts));
                file.seekg(2*frame_bytes,std::ios::cur);
            }
            input.set_device_dirty(false);
            if (!file.read(reinterpret_cast<char*>(input.data()),frame_bytes)) throw std::runtime_error("guard source read failed");
            for (float value:input)
                if (!std::isfinite(value) || value<0 || value>10000) throw std::invalid_argument("invalid guard source value");
            input.set_host_dirty();
            Image* current=&input;
            for (int step=0;step<=iterations;++step) {
                checked(rc_pq_p010_left(*current,previous,y,uv,stats));
                checked(plan.reconstruct(y.raw_buffer(),uv.raw_buffer(),reconstructed));
                if (step==0 && !sequence) save(std::string(argv[4])+".reconstructed.f32",reconstructed);
                if (step==iterations) break;
                Image* next=current==&ping?&pong:&ping;
                checked(sa_rc_ray_guard(*current,reconstructed,target,attenuation,*next));
                current=next;
            }
            checked(reconstructed.copy_to_host());
            checked(current->copy_to_host());
            last_maximum=0;
            for (float value:reconstructed) last_maximum=std::max(last_maximum,double(value));
            if (!sequence) {
                save(std::string(argv[4])+".guarded.f32",*current);
                save(std::string(argv[4])+".final-reconstructed.f32",reconstructed);
                continue;
            }
            checked(y.copy_to_host());
            checked(uv.copy_to_host());
            packed.write(reinterpret_cast<const char*>(y.data()),y.size_in_bytes());
            packed.write(reinterpret_cast<const char*>(uv.data()),uv.size_in_bytes());
            double loss=0,minimum=1;
            size_t affected=0;
            for (int yy=0;yy<height;++yy) for (int x=0;x<width;++x) {
                const double before=.2627002120112671*input(x,yy,0)+.6779980715188708*input(x,yy,1)+.0593017164698620*input(x,yy,2);
                const double after=.2627002120112671*(*current)(x,yy,0)+.6779980715188708*(*current)(x,yy,1)+.0593017164698620*(*current)(x,yy,2);
                const double gain=before>0?after/before:1;
                loss+=before-after;
                minimum=std::min(minimum,gain);
                affected+=gain<.99999;
            }
            report << "{\"pts\":" << pts << ",\"model_max_channel\":" << last_maximum
                   << ",\"mean_luminance_loss\":" << loss/(double(width)*height)
                   << ",\"affected_fraction\":" << affected/(double(width)*height)
                   << ",\"minimum_ray_scale\":" << minimum << "}\n";
            if (!packed || !report) throw std::runtime_error("guard sequence write failed");
        }
        const auto elapsed=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        std::cout << "{\"frames\":" << frame_count << ",\"iterations\":" << iterations << ",\"target\":" << target
                  << ",\"model_max_channel\":" << last_maximum << ",\"diagnostic_elapsed_ms\":" << elapsed << "}\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 2;
    }
}
