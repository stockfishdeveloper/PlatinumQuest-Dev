// respawn.inc   Respawn as a way to travel (nav/trip_search/respawn.py). Included at the end of trip_sim.cpp.
//
// The game's rule: a marble that left the map comes back at the spawn trigger nearest to its last touch. "Touch" means that a box of
// half size radius + 1 around the marble holds map geometry; the game looks every 50 ms (about 3 ticks of 16 ms). The trigger of the
// previous spawn is always skipped, so the nearest and the second nearest trigger are both needed.
namespace respawn {

const int REPLY_TICKS = 4;                  // 16 ms ticks in one 64 ms decision
const double TOUCH_REACH = 1.;              // the box is this much larger than the marble

// Does triangle i of the map meet the box with centre c and half size h? (separating axes)
bool triangle_meets_box(const Map& map, int i, const V3& c, double h) {
    double v[3][3], edge[3][3];
    for (int a = 0; a < 3; a++) {
        v[a][0] = map.tri[i * 9 + a * 3] - c.x;
        v[a][1] = map.tri[i * 9 + a * 3 + 1] - c.y;
        v[a][2] = map.tri[i * 9 + a * 3 + 2] - c.z;
    }
    for (int d = 0; d < 3; d++) {
        const double lo = std::min(v[0][d], std::min(v[1][d], v[2][d]));
        const double hi = std::max(v[0][d], std::max(v[1][d], v[2][d]));
        if (lo > h || hi < -h) return false;
    }
    for (int a = 0; a < 3; a++)
        for (int d = 0; d < 3; d++) edge[a][d] = v[(a + 1) % 3][d] - v[a][d];
    const double n[3] = {edge[0][1] * edge[1][2] - edge[0][2] * edge[1][1],
                         edge[0][2] * edge[1][0] - edge[0][0] * edge[1][2],
                         edge[0][0] * edge[1][1] - edge[0][1] * edge[1][0]};
    if (std::fabs(n[0] * v[0][0] + n[1] * v[0][1] + n[2] * v[0][2]) > h * (std::fabs(n[0]) + std::fabs(n[1]) + std::fabs(n[2]))) return false;
    for (int a = 0; a < 3; a++) {
        for (int k = 0; k < 3; k++) {
            const int b = (a + 1) % 3, c2 = (a + 2) % 3;
            double axis[3], lo = 1e300, hi = -1e300;
            axis[a] = 0.; axis[b] = -edge[k][c2]; axis[c2] = edge[k][b];
            for (int q = 0; q < 3; q++) {
                const double p = axis[0] * v[q][0] + axis[1] * v[q][1] + axis[2] * v[q][2];
                lo = std::min(lo, p); hi = std::max(hi, p);
            }
            const double reach = h * (std::fabs(axis[0]) + std::fabs(axis[1]) + std::fabs(axis[2]));
            if (lo > reach || hi < -reach) return false;
        }
    }
    return true;
}

bool touches(Map& map, const V3& c, double h) {
    static thread_local std::vector<int> ids;
    double lo[3] = {c.x - h, c.y - h, c.z - h}, hi[3] = {c.x + h, c.y + h, c.z + h};
    query_aabb(map, lo, hi, ids);
    for (int i : ids) if (triangle_meets_box(map, i, c, h)) return true;
    return false;
}

// The last touch on a path of positions (one a tick), as the game sees it when its last look was `phase` ticks before the end.
bool last_touch(Map& map, const std::vector<V3>& path, double radius, int phase, V3& touch) {
    for (int i = (int)path.size() - 1 - phase; i >= 0; i -= 3)
        if (touches(map, path[i], radius + TOUCH_REACH)) { touch = path[i]; return true; }
    return false;
}

void two_nearest_spawns(const double* spawns, int count, const V3& p, int& nearest, int& second) {
    double d1 = 1e300, d2 = 1e300;
    nearest = second = -1;
    for (int i = 0; i < count; i++) {
        const double dx = spawns[i * 3] - p.x, dy = spawns[i * 3 + 1] - p.y, dz = spawns[i * 3 + 2] - p.z;
        const double d = dx * dx + dy * dy + dz * dz;
        if (d < d1) { d2 = d1; second = nearest; d1 = d; nearest = i; }
        else if (d < d2) { d2 = d; second = i; }
    }
}

// Out of the in-bounds box (lo xyz, hi xyz) by more than the marble's radius?
bool outside(const double* box, double r, const V3& p) {
    return p.x < box[0] - r || p.y < box[1] - r || p.z < box[2] - r || p.x > box[3] + r || p.y > box[4] + r || p.z > box[5] + r;
}

bool on_ground(Map& map, const V3& p, double reach) {
    static thread_local std::vector<Contact> cs;
    static thread_local std::vector<Event> ambient;
    ambient.clear();
    contacts(map, p, reach, cs, &ambient);
    for (auto& c : cs) if (c.normal.z > .6) return true;
    return false;
}

void set_reply_yaw(State& s, double yaw) { const double y = f32(yaw); s.yaw = y; s.next_yaw = y; s.has_next_yaw = true; }

}  // namespace respawn

// For building the way-out tables (tools/trip_models/build_respawn_table.py). jobs: rows (cell, action) whose action left the map.
// t_out: seconds until out of the box (-1: not within 6 s). s_out: the two spawn triggers nearest to the last touch.
DLL void rs_exits(void* map_handle, const double* template_row, const float* cells, const int* jobs, int njobs, const double* yaws,
                  const double* box, const double* spawns, int nspawns, float* t_out, short* s_out) {
    using namespace respawn;
    Map& map = *(Map*)map_handle; std::vector<Event> ev; State base; unpack(template_row, base); const double r = base.radius;
    for (int q = 0; q < njobs; q++) {
        const float* cell = cells + (size_t)jobs[q * 2] * 6; const int act = jobs[q * 2 + 1];
        State s = base; s.p = V3{cell[0], cell[1], cell[2]}; s.v = V3{cell[3], cell[4], cell[5]}; s.w = V3{-cell[4] / r, cell[3] / r, 0.};
        s.yaw = s.next_yaw = yaws[act / 2];
        t_out[q] = -1.f; s_out[q * 2] = s_out[q * 2 + 1] = -1;
        std::vector<V3> path; path.reserve(400); bool out = false; V3 touch = s.p;
        while (path.size() < 375 && !out) {
            Move mv{1., 1., 0., act % 2 == 1 && path.empty(), false, false}; ev.clear();
            if (step(map, s, mv, 16, ev)) break;
            path.push_back(s.p); out = outside(box, r, s.p);
        }
        if (!out) continue;
        last_touch(map, path, r, 0, touch);
        int first, second; two_nearest_spawns(spawns, nspawns, touch, first, second);
        s_out[q * 2] = (short)first; s_out[q * 2 + 1] = (short)second; t_out[q] = (float)(path.size() * .016);
    }
}

// The fastest way off the map: a best-first search over the trip search's actions, guided by the way-out table F (cells x pairs, ticks).
// after_pair[q] / after_spawn[s]: seconds from leaving the map to the whole group collected when the marble comes back there (inf: no way).
struct RsArgs { double box[6], weight, time_box_s, bound, yaw0; long long clock0, max_expansions; int npairs, nspawns, previous, segment; };
struct RsOut { double t, t_out; long long expansions; int spawn, nsegments, npositions; };

DLL int rs_search(void* map_handle, void* model_handle, const uint16_t* F, const double* after_pair, const double* after_spawn, const double* spawns,
                  const double* row0, const double* move0, const double* pending0, const double* actions, const RsArgs* args, RsOut* O,
                  int* segments_out, double* positions_out) {
    using namespace respawn;
    struct Node { State s; Mv current, pending; double yaw, to_go; int parent, heading, jump, replies, first_pos, depth; };
    const double started = qpc_now(), inf = std::numeric_limits<double>::infinity();
    Map& map = *(Map*)map_handle; const TModel& model = *(TModel*)model_handle; const RsArgs& a = *args; const double r = row0[9];
    std::memset(O, 0, sizeof *O);
    Mv move_of[32]; double yaw_of[32];
    for (int i = 0; i < 32; i++) { std::memcpy(move_of[i].a, actions + i * 7, 48); yaw_of[i] = actions[i * 7 + 6]; }

    auto to_go = [&](const State& s) {      // the table's seconds to the group collected; -1: a place the model does not know
        const int c = model.cell(s.p.x, s.p.y, s.p.z, s.v.x, s.v.y);
        if (c < 0) return -1.;
        double best = inf; const uint16_t* f = F + (size_t)c * a.npairs;
        for (int q = 0; q < a.npairs; q++) if (f[q] != 65535) best = std::min(best, f[q] * .016 + after_pair[q]);
        return best;
    };

    std::vector<Node> nodes; nodes.reserve(4096);
    std::vector<double> positions, seg;                    // x y z vx vy after every reply: of all nodes, of the segment being tried
    std::unordered_map<K2, int, K2H> reached; std::vector<Event> ev;
    typedef std::pair<double, int> Entry;
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> open;
    {
        Node z; unpack(row0, z.s); std::memcpy(z.current.a, move0, 48); std::memcpy(z.pending.a, pending0, 48); z.yaw = a.yaw0;
        z.parent = -1; z.heading = z.jump = z.replies = z.first_pos = z.depth = 0; z.to_go = to_go(z.s);
        if (z.to_go < 0) return 0;
        nodes.push_back(z); open.push(Entry(a.weight * z.to_go, 0));
    }
    double best_t = a.bound; int best_node = -1;
    static const int TURN_ROLL[8] = {0, 1, 15, 2, 14, 4, 12, 8}, TURN_JUMP[3] = {0, 2, 14};

    while (!open.empty() && O->expansions < a.max_expansions && nodes.size() < 60000) {
        if (a.time_box_s > 0 && qpc_now() - started >= a.time_box_s) break;
        const int i = open.top().second; open.pop();
        if (nodes[i].depth * .064 + nodes[i].to_go >= best_t) continue;
        O->expansions++;

        // the actions to try: at speed only headings around the travel direction, else every heading; jumps from the ground
        const V3 v = nodes[i].s.v; const bool ground = on_ground(map, nodes[i].s.p, r + .03);
        int headings[24], jumps[24], count = 0;
        if (py_hypot(v.x, v.y) > 6.) {
            const int k0 = (((int)std::nearbyint(std::atan2(v.y, v.x) / (2 * PI_ / NHD))) % NHD + NHD) % NHD;
            for (int d : TURN_ROLL) { headings[count] = (k0 + d) % NHD; jumps[count++] = 0; }
            if (ground) for (int d : TURN_JUMP) { headings[count] = (k0 + d) % NHD; jumps[count++] = 1; }
        } else {
            for (int k = 0; k < NHD; k++) { headings[count] = k; jumps[count++] = 0; }
            if (ground) for (int k = 0; k < NHD; k += 2) { headings[count] = k; jumps[count++] = 1; }
        }

        for (int q = 0; q < count; q++) {
            State s = nodes[i].s; Mv current = nodes[i].current, pending = nodes[i].pending; double yaw = nodes[i].yaw;
            const int heading = headings[q], jump = jumps[q];
            int replies = 0, out_tick = -1; bool ok = true; seg.clear();
            for (;;) {
                for (int w = 0; w < REPLY_TICKS && ok && out_tick < 0; w++) {
                    s.clock_ms = a.clock0 + (long long)(nodes[i].depth + replies) * 64 + 16LL * w;
                    if (w == 0) set_reply_yaw(s, yaw);
                    ev.clear();
                    if (step(map, s, mk(w == 0 ? current : pending), 16, ev)) ok = false;
                    else if (outside(a.box, r, s.p)) out_tick = w;
                }
                if (!ok) break;
                const double now[5] = {s.p.x, s.p.y, s.p.z, s.v.x, s.v.y}; seg.insert(seg.end(), now, now + 5);
                const int action = heading * 2 + (replies == 0 && jump ? 1 : 0);
                current = pending; pending = move_of[action]; yaw = yaw_of[action]; replies++;
                if (out_tick >= 0) break;
                if (replies >= a.segment) {      // a segment ends on the ground, or goes on through the air
                    if (replies >= SMAXR) { ok = false; break; }
                    if (on_ground(map, s.p, r + .03)) break;
                }
            }
            if (!ok) continue;

            const int depth = nodes[i].depth + replies; double left = 0.;
            if (out_tick >= 0) {                 // off the map: where will it come back?
                V3 touch = nodes[i].s.p;
                for (int w = replies - 1; w >= 0; w--) {
                    const V3 p{seg[w * 5], seg[w * 5 + 1], seg[w * 5 + 2]};
                    if (touches(map, p, r + TOUCH_REACH)) { touch = p; break; }
                }
                int first, second; two_nearest_spawns(spawns, a.nspawns, touch, first, second);
                const int spawn = first == a.previous ? second : first;
                if (spawn < 0) continue;
                const double t_out = (depth - 1) * .064 + (out_tick + 1) * .016, t = t_out + after_spawn[spawn];
                if (!(t < best_t)) continue;
                best_t = t; best_node = (int)nodes.size(); O->t = t; O->t_out = t_out; O->spawn = spawn;
            } else {
                left = to_go(s); if (left < 0) left = nodes[i].to_go;
                if (!std::isfinite(left) || depth * .064 + left >= best_t) continue;
                const double speed = py_hypot(s.v.x, s.v.y);
                const long long direction = speed >= 1. ? ((long long)(((std::atan2(s.v.y, s.v.x) + PI_) / (2 * PI_)) * 16)) % 16 : 16;
                const long long SHIFT = 1 << 20;
                const K2 key{((unsigned long long)((long long)std::floor(s.p.x * 2) + SHIFT) << 42) | ((unsigned long long)((long long)std::floor(s.p.y * 2) + SHIFT) << 21) | (unsigned long long)((long long)std::nearbyint(s.p.z / .5) + SHIFT),
                             ((unsigned long long)direction << 32) | (unsigned long long)std::floor(speed / 1.5)};
                auto it = reached.find(key);
                if (it != reached.end() && it->second <= depth) continue;
                reached[key] = depth;
            }
            Node z; z.s = s; z.current = current; z.pending = pending; z.yaw = yaw; z.to_go = left; z.parent = i; z.heading = heading; z.jump = jump;
            z.replies = replies; z.first_pos = (int)positions.size(); z.depth = depth;
            positions.insert(positions.end(), seg.begin(), seg.end()); nodes.push_back(z);
            if (out_tick < 0) open.push(Entry(depth * .064 + a.weight * left, (int)nodes.size() - 1));
        }
    }
    if (best_node < 0) return 0;
    std::vector<int> chain; for (int q = best_node; q > 0; q = nodes[q].parent) chain.push_back(q);
    for (size_t z = chain.size(); z-- > 0;) {
        const Node& x = nodes[chain[z]]; int* out = segments_out + (size_t)O->nsegments++ * 3;
        out[0] = x.heading; out[1] = x.jump; out[2] = x.replies;
        std::memcpy(positions_out + (size_t)O->npositions * 5, &positions[x.first_pos], sizeof(double) * 5 * x.replies); O->npositions += x.replies;
    }
    return 1;
}

// Super Speed shots off the map. From the marble's exact state, n reply sequences (L replies of 7 numbers each: the move and the camera yaw;
// the last one is repeated) are followed until the marble is off the map, it rolls on the ground for a second after the kick, or max_replies.
// Per shot: t_out seconds until off the map (-1: it stays on); replies used; touch (n x 3 x 3) the last touch for each of the three possible
// phases of the game's 50 ms look; positions (n x max_replies x 5, may be null) the state after every reply.
DLL void rs_shots(void* map_handle, const double* row0, const double* move0, const double* pending0, double yaw0, long long clock0, const double* seq,
                  int n, int L, int max_replies, const double* box, double* t_out, int* replies_out, double* positions, double* touch) {
    using namespace respawn;
    Map& map = *(Map*)map_handle; const double r = row0[9]; std::vector<Event> ev;
    for (int q = 0; q < n; q++) {
        State s; unpack(row0, s); Mv current, pending; std::memcpy(current.a, move0, 48); std::memcpy(pending.a, pending0, 48);
        double yaw = yaw0; std::vector<V3> path; bool out = false, bad = false; int j = 0, tick = 0, rolling = 0;
        t_out[q] = -1.;
        for (; j < max_replies && !out && !bad; j++) {
            for (int w = 0; w < REPLY_TICKS && !out && !bad; w++) {
                s.clock_ms = clock0 + (long long)j * 64 + 16LL * w;
                if (w == 0) set_reply_yaw(s, yaw);
                ev.clear(); if (step(map, s, mk(w == 0 ? current : pending), 16, ev)) bad = true;
                path.push_back(s.p); tick = w; out = outside(box, r, s.p);
            }
            if (positions) { double* o = positions + ((size_t)q * max_replies + j) * 5; o[0] = s.p.x; o[1] = s.p.y; o[2] = s.p.z; o[3] = s.v.x; o[4] = s.v.y; }
            const double* reply = seq + ((size_t)q * L + std::min(j, L - 1)) * 7;
            current = pending; std::memcpy(pending.a, reply, 48); yaw = reply[6];
            if (j > 6 && !out) { rolling = on_ground(map, s.p, r + .03) ? rolling + 1 : 0; if (rolling > 16) break; }
        }
        replies_out[q] = j;
        if (!out || bad) continue;
        for (int phase = 0; phase < 3 && touch; phase++) {
            V3 p = path[0]; last_touch(map, path, r, phase, p);
            double* o = touch + (q * 3 + phase) * 3; o[0] = p.x; o[1] = p.y; o[2] = p.z;
        }
        t_out[q] = (j - 1) * .064 + (tick + 1) * .016;
    }
}
