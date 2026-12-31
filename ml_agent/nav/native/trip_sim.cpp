// trip_sim.cpp (2026-12-30)  The compiled physics of the planner (included unchanged) + the whole trip search in C++: trip_search8a with powers at any
// point of a trip (nav/trip_search/tripcore8.py, trip_search8a). Same work budget -> the same plans as the Python form.
#include "marble_sim.cpp"
#include <queue>

namespace {
const double PI_ = 3.141592653589793;
struct TModel {
    std::vector<long long> key; std::vector<int> val; size_t mask; double cx;
    void build(const long long* k, int n) {
        size_t c = 1; while (c < (size_t)n * 2 + 16) c <<= 1; mask = c - 1; key.assign(c, -1); val.assign(c, -1);
        for (int i = 0; i < n; i++) { size_t h = hash(k[i]); while (key[h] != -1 && key[h] != k[i]) h = (h + 1) & mask; key[h] = k[i]; val[h] = i; }
    }
    size_t hash(long long k) const { unsigned long long x = (unsigned long long)k; x ^= x >> 31; x *= 0x9E3779B97F4A7C15ull; x ^= x >> 29; return (size_t)x & mask; }
    int get(long long k) const { size_t h = hash(k); while (key[h] != -1) { if (key[h] == k) return val[h]; h = (h + 1) & mask; } return -1; }
    static long long pk(long long x, long long y, long long z, long long hb, long long sb) { return ((x + 2048) << 40) | ((y + 2048) << 28) | ((z + 2048) << 16) | (hb << 8) | sb; }
    int cell(double px, double py, double pz, double vx, double vy) const {
        double sp = py_hypot(vx, vy); long long hb = sp >= 2. ? ((long long)(((std::atan2(vy, vx) + PI_) / (2 * PI_)) * 8)) % 8 : 8;
        long long x, y, zb;
        if (cx == 1.) { x = (long long)std::floor(px); y = (long long)std::floor(py); zb = (long long)std::nearbyint(pz / .5); }
        else { x = (long long)std::floor(px / cx); y = (long long)std::floor(py / cx); zb = (long long)std::nearbyint(pz / (.5 * cx)); }
        long long sb = 0; if (sp >= 2.) { double q = std::floor((sp - 2.) / 4.); sb = 1 + (q > 4. ? 4 : (long long)q); }
        int c = get(pk(x, y, zb, hb, sb)); if (c >= 0) return c;
        static const int DZ[3] = {0, -1, 1}, DS[5] = {0, -1, 1, -2, 2};
        for (int a = 0; a < 3; a++) for (int b = 0; b < 5; b++) {
            if (!(DZ[a] || DS[b])) continue;
            long long s2 = sb + DS[b]; if (s2 < 0 || s2 > 5) continue;
            c = get(pk(x, y, zb + DZ[a], s2 ? hb : 8, s2)); if (c >= 0) return c;
        }
        if (hb != 8) for (int d = 1; d >= -1; d -= 2) { c = get(pk(x, y, zb, ((hb + d) % 8 + 8) % 8, sb)); if (c >= 0) return c; }
        return -1;
    }
};
struct Mv { double a[6]; };
inline Move mk(const Mv& m) { return Move{m.a[0], m.a[1], m.a[2], m.a[3] != 0, m.a[4] != 0, m.a[5] != 0}; }
struct SNode { State s; Mv mc, pm; double py; int par, k, jump, nseg, pos, n; double h, bm, x; bool hd, plan; unsigned long long k1, k2; };
struct K2 { unsigned long long a, b; bool operator==(const K2& o) const { return a == o.a && b == o.b; } };
struct K2H { size_t operator()(const K2& k) const { unsigned long long x = k.a * 0x9E3779B97F4A7C15ull ^ (k.b + 0x632BE59BD9B4E019ull) * 0xD6E8FEB86659FD93ull; return (size_t)(x ^ (x >> 32)); } };
const int NHD = 16, HOLDN = 12, SMAXR = 47, SBRK = 20;
}

struct TsArgs {   // doubles first, then ints (see trip_native.py)
    double gem[3], lx, ly, hx, hy, zfloor, box_s, bound, wgt, first_x, app_s, app_f, app_v, arr_v, arr_a, airpen, vf, umin, bmin, bpen, upen, bval, bstep, bpower, bmass, breq, p0yaw;
    long long clock0, maxexp, maxwork;
    int seg, airn, hfast, uany, uwin, uone, bwide, has_blast, held, want_pre, kmin, kmax, tries, pooln;
};
struct TsOut {
    double t, speed, h, est, meter, pspeed, py; double m0[6], p0[6], row[68];
    long long nexp, work; int found, approach, nseg, npos, pre_n, pre_nseg, pre_npos, pre_held, leaves;
};

DLL void* ts_model(const long long* keys, int n, double cx) { TModel* t = new TModel(); t->cx = cx; t->build(keys, n); return t; }
DLL void ts_model_free(void* t) { delete (TModel*)t; }
DLL int ts_cell(void* t, double x, double y, double z, double vx, double vy) { return ((TModel*)t)->cell(x, y, z, vx, vy); }

// actm: 32 rows (heading*2+jump) x 7 (move 6 + camera yaw); usem: NH x 2 x HOLD rows x 7. segs_out rows of 3 ints (k, jump, n), pos_out rows of 5.
DLL int ts_search(void* mh, void* th, const uint16_t* T, const double* row0, const double* m0, const double* p0, const double* actm, const double* usem,
                  const TsArgs* A, TsOut* O, int* segs_out, double* pos_out, int* psegs_out, double* ppos_out) {
    const double t0_ = qpc_now(); Map& m = *(Map*)mh; const TModel& tm = *(TModel*)th; const TsArgs& a = *A; const double inf = std::numeric_limits<double>::infinity();
    static thread_local std::vector<SNode> nd; static thread_local std::vector<double> pos; static thread_local std::vector<Contact> cs; static thread_local std::vector<Event> amb, ev;
    static thread_local std::unordered_map<K2, double, K2H> best; nd.clear(); pos.clear(); best.clear(); std::memset(O, 0, sizeof *O);
    Mv ACTV[32]; double ACTY[32]; for (int i = 0; i < 32; i++) { std::memcpy(ACTV[i].a, actm + i * 7, 48); ACTY[i] = actm[i * 7 + 6]; }
    const double gx = a.gem[0], gy = a.gem[1], gz = a.gem[2]; long long work = 0; const double XB = a.bpen / .064, XU = a.upen / .064;
    auto mtime = [&](double x, double y, double z, double vx, double vy, bool& none) { int c = tm.cell(x, y, z, vx, vy); none = c < 0; if (none) return 0.; return T[c] == 65535 ? inf : T[c] * .016; };
    auto gd18 = [&](double x, double y, double z) { double dx = x - gx, dy = y - gy, dz = z - gz; return std::sqrt(dx * dx + dy * dy + dz * dz) / 18.; };
    auto h = [&](double x, double y, double z, double vx, double vy) {
        bool no; double t = mtime(x, y, z, vx, vy, no); if (no) return gd18(x, y, z);
        if (a.hfast && t < 1e9) {
            if (py_hypot(vx, vy) > a.vf) { static const double DT[4] = {.25, .5, .75, 1.};
                for (double dt : DT) { if (dt >= t) break; double t2 = mtime(x + vx * dt * .95, y + vy * dt * .95, z, vx, vy, no); if (no) break; if (t2 + dt < t) t = t2 + dt; } } }
        return t; };
    auto h_air = [&](double x, double y, double z, double vx, double vy, double vz) {
        for (int q = 1; q < 40; q++) { double t = q * .064; int c = tm.cell(x + vx * t, y + vy * t, z + vz * t - 10. * t * t, vx, vy); if (c >= 0) return T[c] == 65535 ? inf : t + T[c] * .016; }
        return gd18(x, y, z) + a.airpen; };
    auto grounded = [&](const State& s) { amb.clear(); contacts(m, s.p, a.clock0 < 0 ? .23 : row0[9] + .03, cs, &amb); size_t n = 0; for (auto& c : cs) { if (n++ >= 64) break; if (c.normal.z > .6) return true; } return false; };
    auto outside = [&](const V3& p) { return p.z < a.zfloor || p.x < a.lx || p.x > a.hx || p.y < a.ly || p.y > a.hy; };
    // one reply: 4 ticks. false = the step failed or the marble left the map. hit: first tick inside the gem's box or -1
    auto rep = [&](State& s, const Mv& mc, const Mv& pm, double py, long long ck, const double* bdv, int* hit) {
        for (int k = 0; k < 4; k++) {
            s.clock_ms = ck + 16LL * k;
            if (k == 0) { if (bdv) s.v = add(s.v, load(bdv)); double y = f32(py); s.yaw = y; s.next_yaw = y; s.has_next_yaw = true; }
            ev.clear(); if (step(m, s, mk(k == 0 ? mc : pm), 16, ev)) return false;
            if (hit) { if (outside(s.p)) return false; if (*hit < 0 && std::fabs(s.p.x - gx) <= .64 && std::fabs(s.p.y - gy) <= .64 && s.p.z - gz >= -.44 && s.p.z - gz <= .84) *hit = k; }
        }
        return true; };
    auto brake_ok = [&](State s, Mv mc, Mv pm, double py, int n0) {
        for (int j = 0; j < SBRK; j++) {
            if (!rep(s, mc, pm, py, a.clock0 + (long long)(n0 + j) * 64, nullptr, nullptr)) return false;
            if (outside(s.p)) return false;
            mc = pm; double vx = s.v.x, vy = s.v.y;
            if (py_hypot(vx, vy) < 1.5 && grounded(s)) return true;
            double sp = std::sqrt(vx * vx + vy * vy), dx = 0., dy = 0.; if (sp > .1) { dx = -vx / sp; dy = -vy / sp; }
            Pending P; P.a[0] = py_round(dy > 0. ? dy : 0., 6); P.a[1] = py_round(-dy > 0. ? -dy : 0., 6); P.a[2] = py_round(-dx > 0. ? -dx : 0., 6); P.a[3] = py_round(dx > 0. ? dx : 0., 6);
            P.a[4] = 0.; P.a[5] = 0.; P.a[6] = 0.; P.a[7] = 0.; P.a[8] = 0.; int hold = 0; double pw = 0., mo[6] = {0, 0, 0, 0, 0, 0}, cam = 0.; translated(P, hold, pw, mo, cam);
            pm.a[0] = mo[0]; pm.a[1] = mo[1]; pm.a[2] = 0.; pm.a[3] = pm.a[4] = pm.a[5] = 0.; py = cam;
        }
        return grounded(s); };
    auto fkey = [&](double x, double y, double z, double vx, double vy, bool air, double vz, unsigned long long& k1, unsigned long long& k2) {
        double sp = py_hypot(vx, vy); long long hd = sp >= 1. ? ((long long)(((std::atan2(vy, vx) + PI_) / (2 * PI_)) * 16)) % 16 : 16;
        k1 = ((unsigned long long)((long long)std::floor(x * 2) + (1 << 20)) << 42) | ((unsigned long long)((long long)std::floor(y * 2) + (1 << 20)) << 21) | (unsigned long long)((long long)std::nearbyint(z / .5) + (1 << 20));
        k2 = ((unsigned long long)hd << 32) | ((unsigned long long)std::floor(sp / 1.5) << 16) | (air ? (unsigned long long)((long long)std::nearbyint(vz / 2.) + 1000) : 0ull); };
    auto blast_dv = [&](double value, double* dv) {   // nav/marble_dynamics/blast.py event(): the ordinary Blast
        if (value < a.breq) return false;
        auto sa = [&](double v) { return f32(g6(f32(v))); };
        double q = sa(value), amount = f32(std::sqrt(q > 0. ? q : 0.)), scalar = sa(f32(amount * -f32(a.bpower))); double g[3] = {0., 0., -1.};
        for (int i = 0; i < 3; i++) dv[i] = f32(f32(sa(f32(scalar * sa(g[i])))) / f32(a.bmass)); return true; };
    struct Seg { State s; Mv mc, pm; double py; int j, hit; bool air; };
    static thread_local std::vector<double> sp_; Seg sg;
    auto segment = [&](const SNode& src, int k, int jump, const double* bdv, const double* useq) {
        const int nu = useq ? HOLDN : 0; const Mv& a0 = ACTV[k * 2]; const double y0 = ACTY[k * 2]; Mv u; double uy; sg.s = src.s; sg.mc = src.mc; sg.pm = src.pm; sg.py = src.py; sp_.clear(); int j = 0;
        for (;;) {
            work++; int hit = -1; if (!rep(sg.s, sg.mc, sg.pm, sg.py, a.clock0 + (long long)(src.n + j) * 64, (bdv && j == 2) ? bdv : nullptr, &hit)) return false;
            sp_.push_back(sg.s.p.x); sp_.push_back(sg.s.p.y); sp_.push_back(sg.s.p.z); sp_.push_back(sg.s.v.x); sp_.push_back(sg.s.v.y);
            sg.mc = sg.pm;
            if (useq && j < nu) { std::memcpy(u.a, useq + j * 7, 48); uy = useq[j * 7 + 6]; sg.pm = u; sg.py = uy; }
            else if (j == 0) { const int i = k * 2 + (jump ? 1 : 0); sg.pm = ACTV[i]; sg.py = ACTY[i]; }
            else { sg.pm = a0; sg.py = y0; }
            j++; sg.j = j; sg.hit = hit; sg.air = false;
            if (hit >= 0) return (!bdv || j >= 3) && j >= nu;
            if (j >= a.seg && (!bdv || j >= 3) && j >= nu) { if (j >= SMAXR) return false; if (grounded(sg.s)) return true; if (a.airn && j >= a.airn) { sg.air = true; return true; } }
        } };
    typedef std::pair<double, int> Q; std::priority_queue<Q, std::vector<Q>, std::greater<Q>> heap;
    {   SNode r; unpack(row0, r.s); std::memcpy(r.mc.a, m0, 48); std::memcpy(r.pm.a, p0, 48); r.py = a.p0yaw; r.par = -1; r.k = r.jump = r.nseg = r.pos = r.n = 0; r.h = h(row0[0], row0[1], row0[2], row0[3], row0[4]); r.bm = a.has_blast ? a.bval : 0.; r.x = 0.; r.hd = a.held != 0; r.plan = false;
        fkey(row0[0], row0[1], row0[2], row0[3], row0[4], false, 0., r.k1, r.k2); best[K2{r.k1, r.k2}] = 0; heap.push(Q(a.wgt * r.h, 0)); nd.push_back(r); }
    bool has = a.bound < 1e17; double st_ = has ? a.bound : 0., sspeed = 0.; int sq = -1; bool sapp = false; long long nexp = 0; double first = -1; static const int REL_[8] = {0, 1, 15, 2, 14, 4, 12, 8}, RELJ_[3] = {0, 2, 14};
    int ak[80], aj[80];
    while (!heap.empty() && nexp < a.maxexp && (int)nd.size() < a.pooln - 40 && work < a.maxwork) {
        if (a.box_s > 0 && qpc_now() - t0_ >= a.box_s) break;
        const int i = heap.top().second; heap.pop(); const int n0 = nd[i].n; const double x0 = nd[i].x;
        if (has && (n0 + x0) * .064 + nd[i].h >= st_) continue;
        { auto it = best.find(K2{nd[i].k1, nd[i].k2}); if (it != best.end() && it->second < n0 + x0) continue; }
        if (first >= 0 && nexp >= (a.first_x * first > 120 ? a.first_x * first : 120.)) break;
        nexp++; const V3 v = nd[i].s.v; const double sp = py_hypot(v.x, v.y); const bool gr = grounded(nd[i].s); int na = 0, k0 = 0;
        auto put = [&](int k, int j) { ak[na] = ((k % NHD) + NHD) % NHD; aj[na++] = j; };
        if (sp > 6.) { k0 = (int)std::nearbyint(std::atan2(v.y, v.x) / (2 * PI_ / NHD)); k0 = ((k0 % NHD) + NHD) % NHD; for (int d : REL_) put(k0 + d, 0); if (gr) for (int d : RELJ_) put(k0 + d, 1); }
        else { for (int k = 0; k < NHD; k++) put(k, 0); if (gr) for (int k = 0; k < NHD; k += 2) put(k, 1); }
        const double bmi = nd[i].bm; double bdv[3]; bool hb = false;
        if (a.has_blast && gr && bmi >= a.bmin) { double bv = bmi + 8 * a.bstep; hb = blast_dv(bv < 1. ? bv : 1., bdv);
            if (hb) { if (a.bwide) { int n1 = na; for (int q = 0; q < n1; q++) if (aj[q] == 1) put(ak[q], 2); } else if (sp > 6.) put(k0, 2); else for (int k = 0; k < NHD; k += 4) put(k, 2); } }
        if (nd[i].hd && n0 <= a.uany && (n0 <= a.uwin || sp > a.umin)) {
            int ku[16], nk = 0; if (sp > 6.) { ku[nk++] = k0; if (!a.uone || n0 <= a.uwin) { ku[nk++] = (k0 + 1) % NHD; ku[nk++] = (k0 + 15) % NHD; } } else for (int k = 0; k < NHD; k++) ku[nk++] = k;
            if (n0 <= a.uwin || !gr) for (int q = 0; q < nk; q++) put(ku[q], 3);
            if (gr) for (int q = 0; q < nk; q++) put(ku[q], 4); }
        for (int q = 0; q < na; q++) {
            const int k = ak[q], jump = aj[q]; if (!segment(nd[i], k, jump, jump == 2 ? bdv : nullptr, jump >= 3 ? usem + ((size_t)(k * 2 + (jump - 3)) * HOLDN) * 7 : nullptr)) continue;
            const int j = sg.j, n1 = n0 + j; double x1, bm1;
            if (jump == 2) { x1 = x0 + XB; bm1 = (3 + 4 * (j - 3)) * a.bstep; } else { x1 = x0 + (jump >= 3 ? XU : 0.); bm1 = bmi + 4 * j * a.bstep; }
            if (!(bm1 < 1.)) bm1 = 1.;
            const V3 p = sg.s.p, w = sg.s.v; const double vh = py_hypot(w.x, w.y); double hv = 0.; unsigned long long k1 = 0, k2 = 0; bool plan = false;
            if (sg.hit >= 0) {
                double t = (n1 - 1 + x1) * .064 + (sg.hit + 1) * .016 + (vh - a.arr_v > 0. ? vh - a.arr_v : 0.) / a.arr_a;
                if ((has && !(t < st_)) || !brake_ok(sg.s, sg.mc, sg.pm, sg.py, n1)) continue;
                plan = true; has = true; st_ = t; sq = (int)nd.size(); sspeed = vh; sapp = false; if (first < 0) first = (double)nexp;
            } else {
                hv = sg.air ? h_air(p.x, p.y, p.z, w.x, w.y, w.z) : h(p.x, p.y, p.z, w.x, w.y); if (!std::isfinite(hv)) continue;
                if (a.app_s > 0 && !sg.air && vh <= a.app_v && hv <= a.app_s) {
                    double t = (n1 + x1) * .064 + a.app_f * hv; if ((has && !(t < st_)) || !brake_ok(sg.s, sg.mc, sg.pm, sg.py, n1)) continue;
                    plan = true; has = true; st_ = t; sq = (int)nd.size(); sspeed = vh; sapp = true; if (first < 0) first = (double)nexp; hv = 0.;
                } else {
                    if (has && (n1 + x1) * .064 + hv >= st_) continue;
                    fkey(p.x, p.y, p.z, w.x, w.y, sg.air, w.z, k1, k2); auto it = best.find(K2{k1, k2}); if (it != best.end() && it->second <= n1 + x1) continue;
                    best[K2{k1, k2}] = n1 + x1;
                }
            }
            SNode r; r.s = sg.s; r.mc = sg.mc; r.pm = sg.pm; r.py = sg.py; r.par = i; r.k = k; r.jump = jump; r.nseg = j; r.pos = (int)pos.size(); r.n = n1; r.h = hv; r.bm = bm1; r.x = x1; r.hd = nd[i].hd && jump < 3; r.plan = plan; r.k1 = k1; r.k2 = k2;
            pos.insert(pos.end(), sp_.begin(), sp_.end()); nd.push_back(r);
            if (!plan) heap.push(Q((n1 + x1) * .064 + a.wgt * hv, (int)nd.size() - 1));
        }
    }
    auto chain = [&](int q, int* segs, double* po, int& ns, int& np) {
        std::vector<int> c; for (; q > 0; q = nd[q].par) c.push_back(q); ns = 0; np = 0;
        for (size_t z = c.size(); z-- > 0;) { const SNode& r = nd[c[z]]; segs[ns * 3] = r.k; segs[ns * 3 + 1] = r.jump; segs[ns * 3 + 2] = r.nseg; ns++; std::memcpy(po + (size_t)np * 5, &pos[r.pos], sizeof(double) * 5 * r.nseg); np += r.nseg; } };
    O->nexp = nexp; O->work = work;
    if (a.want_pre) {
        std::vector<Q> cand; for (int q = 1; q < (int)nd.size(); q++) if (!nd[q].plan && nd[q].n >= a.kmin) cand.push_back(Q((nd[q].n + nd[q].x) * .064 + a.wgt * nd[q].h, q));
        O->leaves = (int)cand.size(); size_t lim = std::min(cand.size(), (size_t)a.tries * 6); std::partial_sort(cand.begin(), cand.begin() + lim, cand.end()); std::vector<int> tried;
        for (size_t z = 0; z < lim; z++) {
            int q = cand[z].second, cut = q; while (nd[cut].n > a.kmax) cut = nd[cut].par;
            if (std::find(tried.begin(), tried.end(), cut) != tried.end() || nd[cut].n < a.kmin) continue;
            if ((int)tried.size() >= a.tries) break;
            tried.push_back(cut); const SNode& r = nd[cut]; if (!brake_ok(r.s, r.mc, r.pm, r.py, r.n)) continue;
            chain(cut, psegs_out, ppos_out, O->pre_nseg, O->pre_npos); O->pre_n = r.n; pack(r.s, O->row); std::memcpy(O->m0, r.mc.a, 48); std::memcpy(O->p0, r.pm.a, 48); O->py = r.py; O->h = r.h;
            O->est = (nd[q].n + nd[q].x) * .064 + nd[q].h; O->meter = r.bm; O->pre_held = r.hd; O->pspeed = py_hypot(r.s.v.x, r.s.v.y); break;
        }
    }
    if (sq >= 0) { O->found = 1; O->approach = sapp; O->t = st_; O->speed = sspeed; chain(sq, segs_out, pos_out, O->nseg, O->npos); }
    return O->found;
}

#include "respawn.inc"
