// Native C shim for Blood Whisperer (blood-whisperer):
// 1. Dynamic loader (dlopen) for CUDA/native ASR backend plugins (e.g. libcohere_cuda.so)
// 2. Non-blocking PipeWire raw f32 PCM audio recorder with live 13-bucket RMS metering (zero /tmp files!)
// 3. Fast Unix domain socket control server & client (daemon control + optional Equibop push-to-mute)
// 4. Wayland SHM pill OSD bridge, clipboard save/restore, direct Hyprland IPC, and bundled chime playback

#define _GNU_SOURCE
#include <ctype.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#ifdef __GLIBC__
#include <malloc.h>
#endif
#include <math.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

// ---------------- 1. Dynamic Backend Loader (Cohere CUDA) ----------------

typedef void *(*fn_cohere_load)(const char *);
typedef void *(*fn_cohere_load_ex)(const char *, int);
typedef void  (*fn_cohere_free)(void *);
typedef int   (*fn_cohere_transcribe)(void *, const float *, int, const int32_t *, int, int32_t, int, int32_t *, int);

static void *g_cohere_dl = NULL;
static fn_cohere_load g_cohere_load = NULL;
static fn_cohere_load_ex g_cohere_load_ex = NULL;
static fn_cohere_free g_cohere_free = NULL;
static fn_cohere_transcribe g_cohere_transcribe = NULL;
typedef int   (*fn_cohere_keep_awake)(int);
static fn_cohere_keep_awake g_cohere_keep_awake = NULL; // optional: older plugins lack it
// The engine has one scratch buffer, so only one transcription may run at a time.
static pthread_mutex_t g_engine_mu = PTHREAD_MUTEX_INITIALIZER;

static int ensure_cohere_lib(const char *explicit_lib_path) {
    if (g_cohere_dl) return 0;
    const char *candidates[5];
    int n = 0;
    if (explicit_lib_path && explicit_lib_path[0]) candidates[n++] = explicit_lib_path;

    char exe_dir[512] = {0};
    char p1[640] = {0}, p2[640] = {0};
    ssize_t len = readlink("/proc/self/exe", exe_dir, sizeof(exe_dir) - 1);
    if (len > 0) {
        exe_dir[len] = '\0';
        char *slash = strrchr(exe_dir, '/');
        if (slash) {
            *slash = '\0';
            snprintf(p1, sizeof(p1), "%s/libcohere_cuda.so", exe_dir);
            snprintf(p2, sizeof(p2), "%s/../native/lib/libcohere_cuda.so", exe_dir);
            candidates[n++] = p1;
            candidates[n++] = p2;
        }
    }
    candidates[n++] = "/usr/local/lib/libcohere_cuda.so";
    candidates[n++] = "libcohere_cuda.so";

    for (int i = 0; i < n; i++) {
        g_cohere_dl = dlopen(candidates[i], RTLD_NOW | RTLD_LOCAL);
        if (g_cohere_dl) break;
    }
    if (!g_cohere_dl) {
        fprintf(stderr, "[blood-whisperer] failed to dlopen libcohere_cuda.so: %s\n", dlerror());
        return -1;
    }
    g_cohere_load = (fn_cohere_load)dlsym(g_cohere_dl, "bw_cohere_load");
    g_cohere_load_ex = (fn_cohere_load_ex)dlsym(g_cohere_dl, "bw_cohere_load_ex");
    g_cohere_free = (fn_cohere_free)dlsym(g_cohere_dl, "bw_cohere_free");
    g_cohere_transcribe = (fn_cohere_transcribe)dlsym(g_cohere_dl, "bw_cohere_transcribe_chunk");
    g_cohere_keep_awake = (fn_cohere_keep_awake)dlsym(g_cohere_dl, "bw_cohere_keep_awake");
    if (!g_cohere_load || !g_cohere_free || !g_cohere_transcribe) {
        fprintf(stderr, "[blood-whisperer] missing symbols in libcohere_cuda.so\n");
        dlclose(g_cohere_dl);
        g_cohere_dl = NULL;
        return -1;
    }
    return 0;
}

uint64_t bw_shim_cohere_load(const char *lib_path, const char *safetensors_path, int32_t use_int8) {
    if (ensure_cohere_lib(lib_path) != 0) return 0;
    void *h = g_cohere_load_ex ? g_cohere_load_ex(safetensors_path, (int)use_int8) : g_cohere_load(safetensors_path);
#ifdef __GLIBC__
    malloc_trim(0);
#endif
    return (uint64_t)(uintptr_t)h;
}

void bw_shim_cohere_free(uint64_t handle) {
    if (handle && g_cohere_free) {
        g_cohere_free((void *)(uintptr_t)handle);
    }
}

int32_t bw_shim_cohere_transcribe(
    uint64_t handle,
    const float *pcm, size_t pcm_len,
    const int32_t *prompt, size_t prompt_len,
    int32_t eos_id, int32_t max_new_tokens,
    int32_t *out_tokens, size_t out_cap
) {
    if (!handle || !g_cohere_transcribe) return -1;
    pthread_mutex_lock(&g_engine_mu);
    int n = g_cohere_transcribe(
        (void *)(uintptr_t)handle,
        pcm, (int)pcm_len,
        prompt, (int)prompt_len,
        eos_id, max_new_tokens,
        out_tokens, (int)out_cap
    );
    pthread_mutex_unlock(&g_engine_mu);
    return (int32_t)n;
}

// Background worker that runs only while recording. It transcribes finished chunks of a long recording
// and, in between, keeps the GPU clocked up, so little is left to do once the user stops talking.

enum { AHEAD_EMPTY = 0, AHEAD_QUEUED, AHEAD_DONE };

static struct {
    pthread_t thread;
    int running;     // main thread only
    int quit;
    int keep_awake;
    int state;
    uint64_t handle;
    float *pcm;
    size_t pcm_len;
    int32_t prompt[32];
    size_t prompt_len;
    int32_t eos_id, max_new_tokens;
    int32_t tokens[1024];
    int32_t n_tokens;
    pthread_mutex_t mu;
    pthread_cond_t cv;
} g_ahead = { .mu = PTHREAD_MUTEX_INITIALIZER, .cv = PTHREAD_COND_INITIALIZER };

static void *ahead_main(void *arg) {
    (void)arg;
    int first = 1;
    pthread_mutex_lock(&g_ahead.mu);
    for (;;) {
        if (g_ahead.state == AHEAD_QUEUED) {
            pthread_mutex_unlock(&g_ahead.mu);
            int32_t n = bw_shim_cohere_transcribe(g_ahead.handle, g_ahead.pcm, g_ahead.pcm_len,
                g_ahead.prompt, g_ahead.prompt_len, g_ahead.eos_id, g_ahead.max_new_tokens, g_ahead.tokens, 1024);
            pthread_mutex_lock(&g_ahead.mu);
            free(g_ahead.pcm);
            g_ahead.pcm = NULL;
            g_ahead.n_tokens = n;
            g_ahead.state = AHEAD_DONE;
            continue;
        }
        if (g_ahead.quit) break;
        int held = 0;
        if (g_ahead.keep_awake && g_cohere_keep_awake) {
            pthread_mutex_unlock(&g_ahead.mu);
            held = g_cohere_keep_awake(first);
            first = 0;
            pthread_mutex_lock(&g_ahead.mu);
            if (held < 0) g_ahead.keep_awake = 0;
        }
        if (held <= 0 && !g_ahead.quit && g_ahead.state != AHEAD_QUEUED) {
            struct timespec ts;
            clock_gettime(CLOCK_REALTIME, &ts);
            ts.tv_nsec += 100 * 1000000L;
            if (ts.tv_nsec >= 1000000000L) { ts.tv_sec++; ts.tv_nsec -= 1000000000L; }
            pthread_cond_timedwait(&g_ahead.cv, &g_ahead.mu, &ts);
        }
    }
    pthread_mutex_unlock(&g_ahead.mu);
    return NULL;
}

int32_t bw_ahead_start(int32_t keep_awake) {
    if (g_ahead.running) return 0;
    g_ahead.quit = 0;
    g_ahead.state = AHEAD_EMPTY;
    g_ahead.keep_awake = keep_awake;
    if (pthread_create(&g_ahead.thread, NULL, ahead_main, NULL) != 0) return -1;
    g_ahead.running = 1;
    return 0;
}

// Queues one chunk (copied). Returns 0, or -1 if the previous one has not been taken yet.
int32_t bw_ahead_submit(uint64_t handle, const float *pcm, size_t pcm_len, const int32_t *prompt, size_t prompt_len,
                        int32_t eos_id, int32_t max_new_tokens) {
    if (!g_ahead.running || pcm_len == 0 || prompt_len > 32) return -1;
    pthread_mutex_lock(&g_ahead.mu);
    int32_t rc = -1;
    if (g_ahead.state == AHEAD_EMPTY && (g_ahead.pcm = (float *)malloc(pcm_len * sizeof(float)))) {
        memcpy(g_ahead.pcm, pcm, pcm_len * sizeof(float));
        memcpy(g_ahead.prompt, prompt, prompt_len * sizeof(int32_t));
        g_ahead.handle = handle;
        g_ahead.pcm_len = pcm_len;
        g_ahead.prompt_len = prompt_len;
        g_ahead.eos_id = eos_id;
        g_ahead.max_new_tokens = max_new_tokens;
        g_ahead.state = AHEAD_QUEUED;
        pthread_cond_signal(&g_ahead.cv);
        rc = 0;
    }
    pthread_mutex_unlock(&g_ahead.mu);
    return rc;
}

// Takes a finished chunk. Returns 1 and sets `n_tokens` (< 0 if inference failed), or 0 if none is ready.
int32_t bw_ahead_take(int32_t *out_tokens, size_t out_cap, int32_t *n_tokens) {
    int32_t rc = 0;
    pthread_mutex_lock(&g_ahead.mu);
    if (g_ahead.state == AHEAD_DONE) {
        int32_t n = g_ahead.n_tokens;
        if (n > (int32_t)out_cap) n = (int32_t)out_cap;
        if (n > 0) memcpy(out_tokens, g_ahead.tokens, (size_t)n * sizeof(int32_t));
        *n_tokens = n;
        g_ahead.state = AHEAD_EMPTY;
        rc = 1;
    }
    pthread_mutex_unlock(&g_ahead.mu);
    return rc;
}

// Stops the worker, first finishing a queued chunk so bw_ahead_take can still collect it.
void bw_ahead_stop(void) {
    if (!g_ahead.running) return;
    pthread_mutex_lock(&g_ahead.mu);
    g_ahead.quit = 1;
    pthread_cond_signal(&g_ahead.cv);
    pthread_mutex_unlock(&g_ahead.mu);
    pthread_join(g_ahead.thread, NULL);
    g_ahead.running = 0;
}

// ---------------- 2. PipeWire Non-Blocking Audio Capture (Zero /tmp files!) ----------------

typedef struct {
    pid_t pid;
    int fd;
    float *samples;
    size_t count;
    size_t cap;
    uint8_t partial[4];
    size_t partial_len;
    float last_rms;
    float buckets[13];
} AudioRec;

extern void bw_osd_update_buckets(int mode, const float *buckets, int count, float fallback_level);

static AudioRec g_rec = { .pid = -1, .fd = -1 };

// Spawns either pw-record --raw (PipeWire >= 1.4) or parec --raw (all PipeWire + PulseAudio versions).
// Verifies child doesn't immediately exit with error so missing tools / old PipeWire fail cleanly!
static int spawn_recorder(int use_parec) {
    int pipefd[2];
    if (pipe2(pipefd, O_CLOEXEC) != 0) return -1;

    pid_t pid = fork();
    if (pid < 0) {
        close(pipefd[0]); close(pipefd[1]);
        return -1;
    }
    if (pid == 0) {
        dup2(pipefd[1], STDOUT_FILENO);
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) { dup2(devnull, STDERR_FILENO); close(devnull); }
        close(pipefd[0]); close(pipefd[1]);
        if (use_parec) {
            execlp("parec", "parec", "--raw", "--format=float32le", "--rate=16000", "--channels=1", (char *)NULL);
        } else {
            execlp("pw-record", "pw-record", "--raw", "--format=f32", "--rate=16000", "--channels=1", "-", (char *)NULL);
        }
        _exit(127);
    }
    close(pipefd[1]);

    // Wait up to 35ms for either pipe data or immediate exec/flag failure (e.g. PipeWire < 1.4 rejecting --raw)
    struct pollfd pfd = { .fd = pipefd[0], .events = POLLIN | POLLHUP };
    int pr = poll(&pfd, 1, 35);
    int st = 0;
    if (waitpid(pid, &st, WNOHANG) == pid) {
        close(pipefd[0]);
        return -1;
    }
    if (pr > 0 && (pfd.revents & POLLHUP) && !(pfd.revents & POLLIN)) {
        usleep(5000);
        if (waitpid(pid, &st, WNOHANG) == pid) {
            close(pipefd[0]);
            return -1;
        }
    }

    int flags = fcntl(pipefd[0], F_GETFL, 0);
    fcntl(pipefd[0], F_SETFL, flags | O_NONBLOCK);
    g_rec.pid = pid;
    g_rec.fd = pipefd[0];
    return 0;
}

int32_t bw_rec_start(void) {
    if (g_rec.pid > 0) return 0;
    if (!g_rec.samples) {
        size_t init_cap = 16000 * 30;
        float *buf = (float *)malloc(init_cap * sizeof(float));
        if (!buf) return -1;
        g_rec.samples = buf;
        g_rec.cap = init_cap;
    }
    g_rec.count = 0;
    g_rec.partial_len = 0;
    g_rec.last_rms = 0.0f;
    memset(g_rec.buckets, 0, sizeof(g_rec.buckets));

    // Try PipeWire native pw-record --raw (PipeWire >= 1.4) first; seamlessly fall back to parec (PipeWire 0.3–1.4 & PulseAudio)
    if (spawn_recorder(0) == 0) return 0;
    if (spawn_recorder(1) == 0) return 0;
    fprintf(stderr, "[blood-whisperer] failed to start audio capture (tried `pw-record --raw` and `parec --raw`)\n");
    return -1;
}

float bw_rec_poll(void) {
    if (g_rec.fd < 0) return 0.0f;
    uint8_t buf[16384];
    double sum_sq = 0.0;
    size_t n_rms = 0;
    for (;;) {
        ssize_t r = read(g_rec.fd, buf, sizeof(buf));
        if (r <= 0) break;
        size_t off = 0;
        if (g_rec.partial_len > 0) {
            size_t need = 4 - g_rec.partial_len;
            size_t take = (size_t)r < need ? (size_t)r : need;
            memcpy(g_rec.partial + g_rec.partial_len, buf, take);
            g_rec.partial_len += take;
            off += take;
            if (g_rec.partial_len == 4) {
                float s;
                memcpy(&s, g_rec.partial, 4);
                if (g_rec.count >= g_rec.cap) {
                    size_t ncap = g_rec.cap * 2;
                    if (ncap > 16000 * 300) ncap = 16000 * 300; // cap 5 minutes
                    if (g_rec.count < ncap) {
                        float *nb = (float *)realloc(g_rec.samples, ncap * sizeof(float));
                        if (nb) { g_rec.samples = nb; g_rec.cap = ncap; }
                    }
                }
                if (g_rec.count < g_rec.cap) g_rec.samples[g_rec.count++] = s;
                sum_sq += (double)s * (double)s;
                n_rms++;
                g_rec.partial_len = 0;
            }
        }
        size_t rem = (size_t)r - off;
        size_t nf = rem / 4;
        if (nf > 0) {
            if (g_rec.count + nf > g_rec.cap) {
                size_t ncap = g_rec.cap;
                while (ncap < g_rec.count + nf && ncap < 16000 * 300) ncap *= 2;
                if (ncap > 16000 * 300) ncap = 16000 * 300;
                if (ncap > g_rec.cap) {
                    float *nb = (float *)realloc(g_rec.samples, ncap * sizeof(float));
                    if (nb) { g_rec.samples = nb; g_rec.cap = ncap; }
                }
            }
            const float *fp = (const float *)(buf + off);
            size_t copy_n = nf;
            if (g_rec.count + copy_n > g_rec.cap) copy_n = g_rec.cap - g_rec.count;
            if (copy_n > 0) {
                memcpy(g_rec.samples + g_rec.count, fp, copy_n * sizeof(float));
                g_rec.count += copy_n;
            }
            for (size_t i = 0; i < nf; i++) { sum_sq += (double)fp[i] * (double)fp[i]; n_rms++; }
            off += nf * 4;
        }
        if (off < (size_t)r) {
            g_rec.partial_len = (size_t)r - off;
            memcpy(g_rec.partial, buf + off, g_rec.partial_len);
        }
    }
    if (n_rms > 0) {
        g_rec.last_rms = (float)sqrt(sum_sq / (double)n_rms);
    }
    // Compute 13 live RMS buckets over the latest ~64ms (1024 samples) for the pill visualizer
    if (g_rec.samples && g_rec.count >= 13) {
        size_t win = g_rec.count < 1024 ? g_rec.count : 1024;
        size_t base = g_rec.count - win;
        size_t step = win / 13;
        if (step < 1) step = 1;
        for (int b = 0; b < 13; b++) {
            size_t s = base + (size_t)b * step;
            size_t e = (b == 12) ? g_rec.count : (s + step);
            double acc = 0.0;
            size_t cnt = e > s ? (e - s) : 1;
            for (size_t k = s; k < e; k++) {
                double v = (double)g_rec.samples[k];
                acc += v * v;
            }
            g_rec.buckets[b] = (float)sqrt(acc / (double)cnt);
        }
    }
    return g_rec.last_rms;
}

void bw_osd_update_live(int32_t mode) {
    bw_osd_update_buckets(mode, g_rec.buckets, 13, g_rec.last_rms);
}

// Stops PipeWire capture, drains remaining pipe bytes, and returns sample count.
int64_t bw_rec_stop(void) {
    if (g_rec.pid > 0) {
        kill(g_rec.pid, SIGTERM);
        // Drain quickly (1ms polling) while pw-record exits
        for (int i = 0; i < 60; i++) {
            bw_rec_poll();
            int st = 0;
            if (waitpid(g_rec.pid, &st, WNOHANG) == g_rec.pid) break;
            usleep(1000);
        }
        int st = 0;
        if (waitpid(g_rec.pid, &st, WNOHANG) == 0) {
            kill(g_rec.pid, SIGKILL);
            waitpid(g_rec.pid, &st, 0);
        }
        bw_rec_poll();
        g_rec.pid = -1;
    }
    if (g_rec.fd >= 0) {
        close(g_rec.fd);
        g_rec.fd = -1;
    }
    return (int64_t)g_rec.count;
}

int64_t bw_rec_count(void) { return (int64_t)g_rec.count; }

// Copies recorded samples [start..start+len) into caller buffer and returns copied count.
int64_t bw_rec_copy(size_t start, float *dst, size_t max_len) {
    if (!g_rec.samples || start >= g_rec.count) return 0;
    size_t avail = g_rec.count - start;
    size_t n = avail < max_len ? avail : max_len;
    memcpy(dst, g_rec.samples + start, n * sizeof(float));
    return (int64_t)n;
}

// Frees oversized capture buffer back to OS after transcription
void bw_rec_clear(void) {
    g_rec.count = 0;
    if (g_rec.cap > 16000 * 30 && g_rec.samples) {
        free(g_rec.samples);
        g_rec.samples = NULL;
        g_rec.cap = 0;
    }
}

// ---------------- 3. Unix Domain Socket Server & Client ----------------

int32_t bw_unix_listen(const char *path) {
    int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
    if (fd < 0) return -1;
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    if (strlen(path) >= sizeof(addr.sun_path)) { close(fd); return -1; }
    strncpy(addr.sun_path, path, sizeof(addr.sun_path) - 1);
    unlink(path);
    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0 || listen(fd, 8) != 0) {
        close(fd);
        return -1;
    }
    chmod(path, 0600);
    return fd;
}

// Waits up to `timeout_ms` for a client command, reads it into `out`, replies `ok\n` or keeps client open.
// Returns bytes read (>0), 0 on timeout, <0 on error.
int32_t bw_unix_poll_cmd(int32_t srv_fd, uint8_t *out, size_t out_cap, int32_t timeout_ms, int32_t *out_client_fd) {
    if (out_client_fd) *out_client_fd = -1;
    struct pollfd pfd = { .fd = srv_fd, .events = POLLIN };
    int pr = poll(&pfd, 1, timeout_ms);
    if (pr <= 0) return 0;
    int cfd = accept4(srv_fd, NULL, NULL, SOCK_CLOEXEC);
    if (cfd < 0) return 0;
    struct timeval tv = { .tv_sec = 1, .tv_usec = 0 };
    setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ssize_t r = read(cfd, out, out_cap);
    if (r <= 0) { close(cfd); return 0; }
    if (out_client_fd) *out_client_fd = cfd;
    else close(cfd);
    return (int32_t)r;
}

void bw_unix_reply_close(int32_t client_fd, const uint8_t *data, size_t len) {
    if (client_fd < 0) return;
    if (data && len > 0) {
        ssize_t _ = write(client_fd, data, len);
        (void)_;
    }
    close(client_fd);
}

void bw_unix_close(int32_t fd) {
    if (fd >= 0) close(fd);
}

// Connects to Unix socket, sends `msg`, reads reply into `reply` (up to `reply_cap`).
// Returns reply byte count (>=0), or -1 on connect error.
int32_t bw_unix_request(const char *path, const uint8_t *msg, size_t msg_len, uint8_t *reply, size_t reply_cap, int32_t timeout_ms) {
    int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) return -1;
    struct timeval tv = { .tv_sec = timeout_ms / 1000, .tv_usec = (timeout_ms % 1000) * 1000 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    if (strlen(path) >= sizeof(addr.sun_path)) { close(fd); return -1; }
    strncpy(addr.sun_path, path, sizeof(addr.sun_path) - 1);
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(fd);
        return -1;
    }
    if (msg && msg_len > 0) {
        ssize_t _ = write(fd, msg, msg_len);
        (void)_;
    }
    int32_t got = 0;
    if (reply && reply_cap > 0) {
        ssize_t r = read(fd, reply, reply_cap);
        if (r > 0) got = (int32_t)r;
    }
    close(fd);
    return got;
}

int32_t bw_getpid(void) {
    return (int32_t)getpid();
}

int64_t bw_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000LL + (int64_t)(ts.tv_nsec / 1000000LL);
}

// Fire-and-forget non-blocking sound playback via double-fork (zero zombies, never blocks dictation).
void bw_play_sound(const char *path) {
    if (!path || !path[0]) return;
    if (access(path, R_OK) != 0) return;
    pid_t p1 = fork();
    if (p1 < 0) return;
    if (p1 == 0) {
        pid_t p2 = fork();
        if (p2 == 0) {
            int dn = open("/dev/null", O_RDWR);
            if (dn >= 0) {
                dup2(dn, STDIN_FILENO);
                dup2(dn, STDOUT_FILENO);
                dup2(dn, STDERR_FILENO);
                if (dn > 2) close(dn);
            }
            execlp("paplay", "paplay", path, (char *)NULL);
            execlp("pw-play", "pw-play", path, (char *)NULL);
            _exit(127);
        }
        _exit(0);
    }
    int st = 0;
    waitpid(p1, &st, 0);
}

// Plays configured sound path, or falls back to bundled CC0 chimes when cfg_path is empty/"default".
// Set cfg_path to "none" or "off" to silence.
void bw_play_sound_or_default(const char *cfg_path, const char *default_filename) {
    if (cfg_path && (strcmp(cfg_path, "none") == 0 || strcmp(cfg_path, "off") == 0)) return;
    if (cfg_path && cfg_path[0] && strcmp(cfg_path, "default") != 0) {
        bw_play_sound(cfg_path);
        return;
    }
    if (!default_filename || !default_filename[0]) return;

    char exe_dir[512] = {0};
    char p1[640] = {0}, p2[640] = {0}, p3[640] = {0}, p4[640] = {0};
    const char *candidates[4];
    int n = 0;
    ssize_t len = readlink("/proc/self/exe", exe_dir, sizeof(exe_dir) - 1);
    if (len > 0) {
        exe_dir[len] = '\0';
        char *slash = strrchr(exe_dir, '/');
        if (slash) {
            *slash = '\0';
            snprintf(p1, sizeof(p1), "%s/assets/sounds/%s", exe_dir, default_filename);
            snprintf(p2, sizeof(p2), "%s/../assets/sounds/%s", exe_dir, default_filename);
            candidates[n++] = p1;
            candidates[n++] = p2;
        }
    }
    const char *home = getenv("HOME");
    if (home && home[0]) {
        snprintf(p3, sizeof(p3), "%s/.local/share/blood-whisperer/sounds/%s", home, default_filename);
        candidates[n++] = p3;
    }
    snprintf(p4, sizeof(p4), "/usr/share/blood-whisperer/sounds/%s", default_filename);
    candidates[n++] = p4;

    for (int i = 0; i < n; i++) {
        if (access(candidates[i], R_OK) == 0) {
            bw_play_sound(candidates[i]);
            return;
        }
    }
}

// Reads current UTF-8 text from Wayland clipboard via wl-paste (bounded timeout, returns bytes or -1).
int32_t bw_clipboard_get(uint8_t *out, size_t cap) {
    if (!out || cap == 0) return -1;
    int pipefd[2];
    if (pipe2(pipefd, O_CLOEXEC) != 0) return -1;
    pid_t pid = fork();
    if (pid < 0) {
        close(pipefd[0]); close(pipefd[1]);
        return -1;
    }
    if (pid == 0) {
        dup2(pipefd[1], STDOUT_FILENO);
        int dn = open("/dev/null", O_RDWR);
        if (dn >= 0) {
            dup2(dn, STDIN_FILENO);
            dup2(dn, STDERR_FILENO);
            if (dn > 2) close(dn);
        }
        close(pipefd[0]); close(pipefd[1]);
        execlp("wl-paste", "wl-paste", "--no-newline", "--type", "text/plain", (char *)NULL);
        _exit(127);
    }
    close(pipefd[1]);
    int flags = fcntl(pipefd[0], F_GETFL, 0);
    fcntl(pipefd[0], F_SETFL, flags | O_NONBLOCK);

    size_t got = 0;
    int64_t deadline = bw_now_ms() + 180;
    while (got < cap) {
        int64_t rem = deadline - bw_now_ms();
        if (rem <= 0) break;
        struct pollfd pfd = { .fd = pipefd[0], .events = POLLIN };
        int pr = poll(&pfd, 1, (int)rem);
        if (pr <= 0) break;
        ssize_t r = read(pipefd[0], out + got, cap - got);
        if (r <= 0) break;
        got += (size_t)r;
    }
    close(pipefd[0]);
    int st = 0;
    if (waitpid(pid, &st, WNOHANG) == 0) {
        usleep(10000);
        if (waitpid(pid, &st, WNOHANG) == 0) {
            kill(pid, SIGKILL);
            waitpid(pid, &st, 0);
            return -1;
        }
    }
    if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) return -1;
    return (int32_t)got;
}

void bw_sleep_ms(int32_t ms) {
    if (ms > 0) usleep((useconds_t)ms * 1000u);
}

// Copies UTF-8 text to Wayland clipboard via wl-copy without hanging on wl-copy's forked daemon FDs.
int32_t bw_clipboard_set(const uint8_t *data, size_t len) {
    int pipefd[2];
    if (pipe2(pipefd, O_CLOEXEC) != 0) return -1;
    pid_t pid = fork();
    if (pid < 0) {
        close(pipefd[0]); close(pipefd[1]);
        return -1;
    }
    if (pid == 0) {
        dup2(pipefd[0], STDIN_FILENO);
        int dn = open("/dev/null", O_WRONLY);
        if (dn >= 0) {
            dup2(dn, STDOUT_FILENO);
            dup2(dn, STDERR_FILENO);
            if (dn > 2) close(dn);
        }
        close(pipefd[0]); close(pipefd[1]);
        execlp("wl-copy", "wl-copy", (char *)NULL);
        _exit(127);
    }
    close(pipefd[0]);
    size_t off = 0;
    while (off < len) {
        ssize_t w = write(pipefd[1], data + off, len - off);
        if (w <= 0) break;
        off += (size_t)w;
    }
    close(pipefd[1]);
    int st = 0;
    waitpid(pid, &st, 0);
    return (WIFEXITED(st) && WEXITSTATUS(st) == 0) ? 0 : -1;
}

// Acquires exclusive non-blocking flock so a second daemon can never stomp a busy live daemon.
int32_t bw_acquire_lock(const char *path) {
    int fd = open(path, O_CREAT | O_RDWR | O_CLOEXEC, 0600);
    if (fd < 0) return -1;
    if (flock(fd, LOCK_EX | LOCK_NB) != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

static int class_is_terminal(const char *cls) {
    if (!cls || !cls[0]) return 0;
    char lc[128];
    size_t len = 0;
    for (const char *p = cls; *p && len + 1 < sizeof(lc); p++) {
        lc[len++] = (char)tolower((unsigned char)*p);
    }
    lc[len] = '\0';
    static const char *const terms[] = {
        "kitty", "alacritty", "foot", "wezterm", "ghostty", "konsole",
        "gnome-terminal", "rio", "warp", "tabby", "hyper", "tilix",
        "terminator", "xterm", "urxvt"
    };
    if (strcmp(lc, "st") == 0) return 1;
    for (size_t i = 0; i < sizeof(terms) / sizeof(terms[0]); i++) {
        if (strstr(lc, terms[i]) != NULL) return 1;
    }
    return 0;
}

static int extract_json_str_field(const char *json, const char *key, char *out, size_t cap) {
    char needle[64];
    snprintf(needle, sizeof(needle), "\"%s\"", key);
    const char *p = strstr(json, needle);
    if (!p) return 0;
    p = strchr(p + strlen(needle), ':');
    if (!p) return 0;
    p++;
    while (*p == ' ' || *p == '\t') p++;
    if (*p != '"') return 0;
    p++;
    size_t len = 0;
    while (*p && *p != '"' && len + 1 < cap) {
        if (*p == '\\' && p[1]) p++;
        out[len++] = *p++;
    }
    out[len] = '\0';
    return len > 0;
}

// Fast direct compositor IPC (~0.2ms, zero subprocess fork) for Hyprland & Niri terminal detection.
int32_t bw_active_window_is_terminal(void) {
    const char *xdg = getenv("XDG_RUNTIME_DIR");
    const char *hypr_sig = getenv("HYPRLAND_INSTANCE_SIGNATURE");
    if (xdg && hypr_sig && hypr_sig[0]) {
        char sock_path[512];
        snprintf(sock_path, sizeof(sock_path), "%s/hypr/%s/.socket.sock", xdg, hypr_sig);
        uint8_t resp[4096];
        int32_t n = bw_unix_request(sock_path, (const uint8_t *)"j/activewindow", 14, resp, sizeof(resp) - 1, 100);
        if (n > 0) {
            resp[n] = '\0';
            char cls[128];
            if (extract_json_str_field((const char *)resp, "class", cls, sizeof(cls))) {
                return class_is_terminal(cls);
            }
        }
        return 0;
    }
    const char *niri_sock = getenv("NIRI_SOCKET");
    if (niri_sock && niri_sock[0]) {
        uint8_t resp[4096];
        int32_t n = bw_unix_request(niri_sock, (const uint8_t *)"\"FocusedWindow\"\n", 16, resp, sizeof(resp) - 1, 100);
        if (n > 0) {
            resp[n] = '\0';
            char app_id[128];
            if (extract_json_str_field((const char *)resp, "app_id", app_id, sizeof(app_id))) {
                return class_is_terminal(app_id);
            }
        }
    }
    return 0;
}

// Resolves a relative path against cwd via realpath so daemon `transcribe` always gets an absolute path.
int32_t bw_realpath(const char *path, uint8_t *out, size_t cap) {
    if (!path || !out || cap == 0) return -1;
    char resolved[PATH_MAX];
    if (!realpath(path, resolved)) return -1;
    size_t len = strlen(resolved);
    if (len >= cap) return -1;
    memcpy(out, resolved, len);
    return (int32_t)len;
}

void bw_exit(int32_t code) {
    _exit(code);
}

void bw_malloc_trim(void) {
#ifdef __GLIBC__
    malloc_trim(0);
#endif
}
