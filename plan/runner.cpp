#include "graph_exp.cpp"
#include <fstream>
#include <iostream>
#include <chrono>
#include <sys/resource.h>

static double peak_rss_mb() {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return double(ru.ru_maxrss) / (1024.0 * 1024.0); // macOS ru_maxrss is in bytes
}

int main(int argc, char **argv) {
    if (argc < 5) {
        cerr << "Usage: runner MODE(c|d) M INPUT OUTPUT\n";
        return 1;
    }
    string mode = argv[1];
    int m = atoi(argv[2]);
    auto t0 = chrono::steady_clock::now();
    if (mode == "c") {
        ifstream in(argv[3], ios::binary | ios::ate);
        check(bool(in), "open input");
        size_t n = in.tellg();
        string raw(n, 0);
        in.seekg(0);
        check(bool(in.read(raw.data(), n)), "read input");
        FILE *fout = fopen(argv[4], "wb");
        check(bool(fout), "open archive");
        graph_encode(raw, fout, m, 15, false, 999999, 999999);
        long arch = ftell(fout);
        fclose(fout);
        double secs = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
        cout << "ENCODE m=" << m << " ring_bits=" << RING_BITS << " mtab_shift=" << MTAB_SHIFT
             << " raw=" << n << " arch=" << arch << " bpb=" << (arch * 8.0 / n)
             << " secs=" << secs << " rss_mb=" << peak_rss_mb() << "\n";
    } else if (mode == "d") {
        FILE *fin = fopen(argv[3], "rb");
        check(bool(fin), "open archive");
        string dec = graph_decode(fin, false);
        fclose(fin);
        ofstream out(argv[4], ios::binary);
        check(bool(out.write(dec.data(), dec.size()).flush()), "write decoded");
        double secs = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
        cout << "DECODE ring_bits=" << RING_BITS << " mtab_shift=" << MTAB_SHIFT
             << " out=" << dec.size() << " secs=" << secs << " rss_mb=" << peak_rss_mb() << "\n";
    } else {
        cerr << "unknown mode\n"; return 1;
    }
    return 0;
}
