#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace b1 {
inline bool width(int k) { return k>=2 && k<=8 && !(k&1); }
// A03 decomposes non-powers of two into descending tiles.
inline double a03_us(int m) {
    if (m<1 || m>8) return std::numeric_limits<double>::infinity();
    return (m&8 ? 103.5 : 0)+(m&4 ? 47.2 : 0)+(m&2 ? 30.8 : 0)+(m&1 ? 23.0 : 0);
}
struct Pipes {
    double host=0, copy=0;
    void add_cpu(int m) { host+=a03_us(m); }
    void add_transfer(bool iq2=false) { copy+=(iq2 ? 2015232. : 3342336.)/24000.; }
    double exposed() const { return (std::max)(host,copy); }
};
struct Cost {
    // Scenario priors in microseconds. Replace with same-host per-bucket observations.
    double trunk4=5000, draft_step=450, head=1204+27, restore=218;
    double cold[4]={}; // sum across routed layers of max(CPU, DMA)
    double us(int k) const {
        if (!width(k)) return std::numeric_limits<double>::infinity();
        double gdn=1+.71*((k+1)-4)/12.; // proxy evaluated at actual input rows
        return trunk4*gdn+head+restore+k*draft_step+cold[k/2-1];
    }
};
struct Controller {
    double p=.70; // conditional match probability, censored after first miss
    double measured[4]={};
    double accepted(int k) const {
        double a=0, reach=1;
        for (int j=0;j<k;++j) { reach*=p; a+=reach; }
        return a;
    }
    int choose(const Cost& c,int limit=8) const {
        double best=0;
        int result=0;
        for (int k=2;k<=8 && k<=limit;k+=2) {
            double t=measured[k/2-1];
            if (!t) t=c.us(k);
            if (!(t>0) || !std::isfinite(t)) continue;
            double score=(1+accepted(k))/t; // includes mandatory target correction/bonus
            if (score>best) { result=k; best=score; }
        }
        return result; // zero -> ordinary decoding
    }
    bool observe(int k,int a,double elapsed_us=0) {
        if (!width(k) || a<0 || a>k || elapsed_us<0 || !std::isfinite(elapsed_us)) return false;
        // Discount successes and actual attempts, not untested rejected suffixes.
        successes=.94*successes+a;
        trials=.94*trials+a+(a<k);
        p=successes/trials;
        double& t=measured[k/2-1];
        if (elapsed_us>0) t=t ? .8*t+.2*elapsed_us : elapsed_us;
        return true;
    }
private:
    double successes=7, trials=10;
};

struct Continuation { const int* tokens; int length, matched; };
struct Draft { int id[8]={}; int mtp=0; };
// step(prefix,n) runs one real draft step, returning -1 on abstention.
// The exact suffix is anchored at the original context, including pending.
template<class Step>
bool propose(int k,Step step,Continuation suffix,Draft& out) {
    out={};
    if (!width(k)) return false;
    for (int i=0;i<k;++i) {
        int token=step(static_cast<const int*>(out.id),i);
        if (token<0) {
            if (token!=-1 || suffix.matched<4 || !suffix.tokens || suffix.length<k) return false;
            for (int j=0;j<i;++j) if (out.id[j]!=suffix.tokens[j]) return false;
            for (int j=i;j<k;++j) {
                if (suffix.tokens[j]<0) return false;
                out.id[j]=suffix.tokens[j];
            }
            return true;
        }
        out.id[i]=token;
        ++out.mtp;
    }
    return true;
}
// Call after stream completion. Commit only the pending input and matched
// prefix to KV. Reconcile MTP from actual target states, then publish tokens.
template<class Cut,class Trim,class Reconcile,class Publish>
bool commit(int k,const Draft& d,Cut c,Trim trim,Reconcile reconcile,Publish publish) {
    int a=c.accepted;
    if (!width(k) || d.mtp<0 || d.mtp>k || a<0 || a>k || c.pending<0 || c.end!=1+a ||
        c.plane!=(a==k ? 0 : 1+a/8) || c.first!=1+(a/8)*8 ||
        (a<k && c.pending==d.id[a])) return false;
    if (!trim(c.end) || !reconcile(d.id,a,d.mtp)) return false;
    publish(d.id,a,c.pending);
    return true;
}
} // namespace b1
