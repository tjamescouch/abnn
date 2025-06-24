#include "logger.h"
#include <filesystem>
#include <iostream>
#include <numeric>
#include <vector>
#include "constants.h"

namespace fs = std::filesystem;
const std::string filename      = "abnn_pass_in_progress.m";
const std::string finalFilename = "abnn_pass.m";

const std::string lossFilename = "loss.m";



/* ctor: open session file, write header */
Logger::Logger(int nIn, int nOut)
: nIn_(nIn), nOut_(nOut)
{
    fs::path p = fs::current_path() / filename;
    mat_.open(p, std::ios::trunc);
    if (!mat_)
        std::cerr << "❌ cannot open " << p << '\n';
    else
        mat_ << "% ABNN animated session\n";

    /* open loss trace file */
    fs::path lp = fs::current_path() / lossFilename;
    loss_.open(lp, std::ios::trunc);
    if (!loss_)
        std::cerr << "❌ cannot open " << lp << '\n';
    else
        loss_ << "% Pass,EMA_Loss\n";
}

/* dtor: close file */
Logger::~Logger() {
    if(loss_) loss_.close();
    if(mat_) mat_.close();
}

/* animate one frame ------------------------------------------------------ */
void Logger::log_samples(const std::vector<float>& in,
                         const std::vector<float>& out)
{
    if(!mat_) return;
    
    // input
    mat_ << "clf;\nhold on;\nylim([0 1]);\n";
    
    mat_ << "xo = [ ";
    for(size_t i=0;i<nOut_;++i){ mat_<<i; mat_<<" "; }
    mat_ << "];\n";
    
    mat_ << "x = [ ";
    for(size_t i=0;i<in.size();++i){ mat_<<i; mat_<<" "; }
    mat_ << "];\n";
    
    mat_ << "y = [ ";
    for(size_t i=0;i<in.size();++i){ mat_<<in[i]; mat_<<" "; }
    mat_ << "];\n";


    // output
    mat_ << "\nz=[";
    for(size_t i=0;i<out.size();++i){ if(i) mat_<<","; mat_<<out[i]; }
    mat_ << "];title('Output');\n";

    mat_ << "scatter(x,y,[],[],[0,0,1]);\n";
    mat_ << "scatter(xo,z,[],[],[0,1,0]);\n";
    mat_ << "hold off; pause(0.03);\n\n";
    
    mat_.flush();
}

/* loss EMA --------------------------------------------------------------- */
void Logger::accumulate_loss(double loss, double teacherRate)
{
    if(step_==0) ema_ = loss;
    else         ema_ = beta_*ema_ + (1.0-beta_)*loss;
    
    
    ++step_;
    
    if(step_ % 10 == 0) flush();
    
    
    
    static std::vector<float> losses;
    static std::vector<float> teacherRates;
    
    losses.push_back(loss);
    teacherRates.push_back(teacherRate);
    
    
    // input
    loss_ << "clf;\nhold on;\nylim([0 1]);\n";
    
    loss_ << "t = [ ";
    for(size_t i=0;i<losses.size();++i){ loss_<< i; loss_<<" "; }
    loss_ << "];\n";
    
    loss_ << "l = [ ";
    for(size_t i=0;i<losses.size();++i){ loss_<<losses[i]; loss_<<" "; }
    loss_ << "];\n";
    
    loss_ << "r = [ ";
    for(size_t i=0;i<teacherRates.size();++i){ loss_<<teacherRates[i]; loss_<<" "; }
    loss_ << "];\n";


    // output
    loss_ << "title('Loss');\n";

    loss_ << "scatter(t,l,[],[],[0,0,1]);\n";
    loss_ << "scatter(t,r,[],[],[0,1,0]);\n";
    loss_ << "hold off; pause(0.03);\n\n";
    

    loss_.flush();
}

void Logger::flush()
{
    /* -------------------- original rotate / reopen ---------------- */
    mat_.flush();
    mat_.close();

    fs::path p         = fs::current_path() / filename;
    fs::path finalPath = fs::current_path() / finalFilename;

    if (fs::exists(p)) {
        try {
            if (fs::exists(finalPath))
                fs::remove(finalPath);

            fs::rename(p, finalFilename);
            std::cout << "📁 Moved existing file to "
                      << finalPath.filename() << '\n';
        }
        catch (const fs::filesystem_error& ex) {
            std::cerr << "⚠️  Warning: Could not backup existing file: "
                      << ex.what() << '\n';
        }
    }

    mat_.open(p, std::ios::trunc);
    if (!mat_)
        std::cerr << "❌ cannot open " << p << '\n';
    else
        mat_ << "% ABNN animated session\n";


}
