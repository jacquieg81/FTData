#include <iostream>
#include <fstream>
#include <chrono>
#include <thread>
#include <csignal>
#include <cstring>
#include <iomanip>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <comedilib.h>

extern "C" {
#include "ATIDAQ/ftconfig.h"
}

// -------------------- GLOBALS --------------------
bool stop = false;
void signalHandler(int) { stop = true; }

// -------------------- CONFIG --------------------
static const char* kDefault_comedi_devname = "/dev/comedi0";
static char* kDefault_ATI_calfile =
    "/home/mithril/Devel/ros2_fri_ws/src/vr_hri/include/vr_hri/FT13192/FT13192.cal"; // Adjust path

#define ATI_FT_CHANNELS 6
#define COMEDI_DAQ_CHAN_SWITCH_DELAY_NS 1000
#define PLOT_THROTTLE_MS 200   // 0.2s throttle

using FTReadings = Eigen::Matrix<double, 6, 1>;

// -------------------- CLASS --------------------
class FTSensorReader {
public:
    FTSensorReader()
        : device(nullptr),
          isDAQSetupDone(false),
          isATISetupDone(false),
          isBiasSet(false),
          ft_config(1),
          human_readable(false), // toggle human readable output
          bias_count(0)
    {
        useStoredBias = true;
        StoredBias << -0.085222, 0.200427, -0.146563, -0.185321, 0.223926, 0.001755;

        std::cout << "Initializing F/T sensor..." << std::endl;

        if (!DAQSetup()) throw std::runtime_error("DAQ setup failed");
        if (!ATISetup()) throw std::runtime_error("ATI setup failed");

        // Open CSV file (truncate to start fresh)
        outFile.open("ft_data.csv", std::ios::out | std::ios::trunc);
        if (!outFile.is_open()) throw std::runtime_error("Failed to open ft_data.csv");
        outFile << "timestamp,fx,fy,fz,tx,ty,tz\n";

        std::cout << "Initialization complete.\n" << std::endl;
    }

    ~FTSensorReader() {
        if (device) comedi_close(device);
        if (cal) destroyCalibration(cal);
        if (outFile.is_open()) outFile.close();
    }

    void run() {
        std::ios::sync_with_stdio(false); // improve pipe streaming
        std::cout.setf(std::ios::unitbuf);

        std::cout << "Starting main F/T loop... Press Ctrl+C to stop.\n";

        auto start_time = std::chrono::steady_clock::now();
        auto last_plot_time = start_time;

        while (!stop) {
            readFTsensor();
            logFT(start_time, last_plot_time);
            std::this_thread::sleep_for(std::chrono::milliseconds(10)); // sensor read rate
        }

        std::cout << "Stopping main loop.\n";
    }

private:
    // -------------------- SETUP --------------------
    bool DAQSetup() {
        if (isDAQSetupDone) return true;

        device = comedi_open(kDefault_comedi_devname);
        if (!device) {
            std::cerr << "Failed to open comedi device " << kDefault_comedi_devname << std::endl;
            return false;
        }
        std::cout << "Opened comedi device " << kDefault_comedi_devname << std::endl;

        isDAQSetupDone = true;
        subdev = 0; chan = 0; range = 1; aref = AREF_GROUND;
        return true;
    }

    bool ATISetup() {
        for (int i = 0; i < ATI_FT_CHANNELS; ++i) {
            SampleReading[i] = 0.0f;
            SampleBias[i] = 0.0f;
            FT[i] = 0.0f;
            initial_bias[i] = 0.0f;
        }

        index = 1;
        cal = createCalibration(kDefault_ATI_calfile, index);
        if (!cal) { std::cerr << "Failed to load calibration file!" << std::endl; return false; }

        SetForceUnits(cal, "N");
        SetTorqueUnits(cal, "N-m");
        SetToolTransform(cal, SampleTT, "mm", "degrees");

        isATISetupDone = true;
        return true;
    }

    // -------------------- READ SENSOR --------------------
    void readFTsensor() {
        for (chan = 0; chan < ATI_FT_CHANNELS; ++chan) {
            maxdata = comedi_get_maxdata(device, subdev, chan);
            comedi_data_read_delayed(device, subdev, chan, range, AREF_DIFF, &data, COMEDI_DAQ_CHAN_SWITCH_DELAY_NS);
            double voltage = comedi_to_phys(data, comedi_get_range(device, subdev, chan, range), maxdata);
            SampleReading[chan] = static_cast<float>(voltage);
        }

        // ------------------- Initial bias -------------------
        if (!isBiasSet) {
            // Accumulate first N readings
            for (int i = 0; i < ATI_FT_CHANNELS; ++i) initial_bias[i] += SampleReading[i];
            bias_count++;

            if (bias_count >= 10) { // average first 10 readings
                for (int i = 0; i < ATI_FT_CHANNELS; ++i)
                    SampleBias[i] = initial_bias[i] / 10.0f;

                Bias(cal, SampleBias);
                isBiasSet = true;
                std::cout << "Initial bias set from first 10 readings." << std::endl;
            }
            return; // skip FT conversion until bias is applied
        }

        ConvertToFT(cal, SampleReading, FT);
    }

    // -------------------- LOG + PLOT --------------------
    void logFT(const std::chrono::steady_clock::time_point& start_time,
               std::chrono::steady_clock::time_point& last_plot_time)
    {
        auto now = std::chrono::steady_clock::now();
        long long ms_since_start = std::chrono::duration_cast<std::chrono::milliseconds>(now - start_time).count();

        // Write CSV every loop
        outFile << ms_since_start;
        for (int i = 0; i < ATI_FT_CHANNELS; ++i)
            outFile << "," << std::fixed << std::setprecision(6) << FT[i];
        outFile << "\n";
        outFile.flush();

        // Only print to plot every PLOT_THROTTLE_MS
        long long ms_since_last_plot = std::chrono::duration_cast<std::chrono::milliseconds>(now - last_plot_time).count();
        if (ms_since_last_plot >= PLOT_THROTTLE_MS) {
            last_plot_time = now;
            std::cout << std::fixed << std::setprecision(6)
                      << FT[0] << " " << FT[1] << " " << FT[2] << " "
                      << FT[3] << " " << FT[4] << " " << FT[5] << std::endl;
        }
    }

private:
    comedi_t* device;
    Calibration* cal = nullptr;

    bool isDAQSetupDone;
    bool isATISetupDone;
    bool isBiasSet;
    bool useStoredBias;

    int subdev, chan, range, aref;
    lsampl_t data, maxdata;

    float SampleReading[ATI_FT_CHANNELS];
    float SampleBias[ATI_FT_CHANNELS];
    float SampleTT[ATI_FT_CHANNELS] = {0};
    float FT[ATI_FT_CHANNELS];
    float initial_bias[ATI_FT_CHANNELS];
    int8_t ft_config;
    FTReadings StoredBias;

    int bias_count;
    unsigned short index;

    std::ofstream outFile;
    bool human_readable;
};

// -------------------- MAIN --------------------
int main() {
    std::signal(SIGINT, signalHandler);

    try {
        FTSensorReader reader;
        reader.run();
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }

    std::cout << "Exiting gracefully." << std::endl;
    return 0;
}
