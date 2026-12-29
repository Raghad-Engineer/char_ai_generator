// micro-gpt-cpp-build-your-own-ai
// Minimal character-level causal self-attention language model built from scratch in C++20.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

struct Vocab {
    std::string id_to_char;
    std::unordered_map<char, int> char_to_id;

    explicit Vocab(const std::string& text) {
        for (char c : text) {
            if (!char_to_id.contains(c)) {
                char_to_id[c] = static_cast<int>(id_to_char.size());
                id_to_char.push_back(c);
            }
        }
    }

    int size() const {
        return static_cast<int>(id_to_char.size());
    }
};

std::vector<float> softmax(const std::vector<float>& logits) {
    float max_v = *std::max_element(logits.begin(), logits.end());
    std::vector<float> p(logits.size());
    float sum = 0.0f;
    for (size_t i = 0; i < logits.size(); ++i) {
        p[i] = std::exp(logits[i] - max_v);
        sum += p[i];
    }
    for (float& v : p) {
        v /= sum;
    }
    return p;
}

class MicroGPT {
public:
    MicroGPT(int vocab_size, int dim, int ctx_len, uint32_t seed = 42)
        : V_(vocab_size), D_(dim), T_(ctx_len), rng_(seed) {
        std::normal_distribution<float> dist(0.0f, 0.15f);
        auto init = [&](size_t n) {
            std::vector<float> v(n);
            for (float& x : v) {
                x = dist(rng_);
            }
            return v;
        };
        tok_emb_ = init(static_cast<size_t>(V_) * D_);
        pos_emb_ = init(static_cast<size_t>(T_) * D_);
        w_q_ = init(static_cast<size_t>(D_) * D_);
        w_k_ = init(static_cast<size_t>(D_) * D_);
        w_v_ = init(static_cast<size_t>(D_) * D_);
        lm_head_ = init(static_cast<size_t>(D_) * V_);
    }

    float train_step(const std::vector<int>& seq, float lr) {
        const int L = static_cast<int>(seq.size()) - 1;
        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D_));

        std::vector<std::vector<float>> x(L, std::vector<float>(D_, 0.0f));
        for (int t = 0; t < L; ++t) {
            for (int d = 0; d < D_; ++d) {
                x[t][d] = tok_emb_[seq[t] * D_ + d] + pos_emb_[t * D_ + d];
            }
        }

        std::vector<std::vector<float>> q(L, std::vector<float>(D_, 0.0f));
        std::vector<std::vector<float>> k(L, std::vector<float>(D_, 0.0f));
        std::vector<std::vector<float>> v(L, std::vector<float>(D_, 0.0f));
        for (int t = 0; t < L; ++t) {
            for (int o = 0; o < D_; ++o) {
                for (int i = 0; i < D_; ++i) {
                    q[t][o] += x[t][i] * w_q_[i * D_ + o];
                    k[t][o] += x[t][i] * w_k_[i * D_ + o];
                    v[t][o] += x[t][i] * w_v_[i * D_ + o];
                }
            }
        }

        std::vector<float> g_lm(lm_head_.size(), 0.0f);
        std::vector<float> g_wv(w_v_.size(), 0.0f);
        std::vector<float> g_tok(tok_emb_.size(), 0.0f);
        std::vector<float> g_pos(pos_emb_.size(), 0.0f);

        float total_loss = 0.0f;
        for (int t = 0; t < L; ++t) {
            std::vector<float> scores(t + 1, 0.0f);
            for (int s = 0; s <= t; ++s) {
                float dot = 0.0f;
                for (int d = 0; d < D_; ++d) {
                    dot += q[t][d] * k[s][d];
                }
                scores[s] = dot * inv_sqrt_d;
            }
            auto att = softmax(scores);

            std::vector<float> h(D_, 0.0f);
            for (int s = 0; s <= t; ++s) {
                for (int d = 0; d < D_; ++d) {
                    h[d] += att[s] * v[s][d];
                }
            }

            std::vector<float> logits(V_, 0.0f);
            for (int c = 0; c < V_; ++c) {
                for (int d = 0; d < D_; ++d) {
                    logits[c] += h[d] * lm_head_[d * V_ + c];
                }
            }
            auto probs = softmax(logits);
            int target = seq[t + 1];
            total_loss -= std::log(std::max(probs[target], 1e-7f));

            std::vector<float> dlogits = probs;
            dlogits[target] -= 1.0f;

            std::vector<float> dh(D_, 0.0f);
            for (int d = 0; d < D_; ++d) {
                for (int c = 0; c < V_; ++c) {
                    dh[d] += dlogits[c] * lm_head_[d * V_ + c];
                    g_lm[d * V_ + c] += h[d] * dlogits[c];
                }
            }
            for (int s = 0; s <= t; ++s) {
                for (int d = 0; d < D_; ++d) {
                    float dv = att[s] * dh[d];
                    for (int i = 0; i < D_; ++i) {
                        g_wv[i * D_ + d] += x[s][i] * dv;
                        float dx = dv * w_v_[i * D_ + d];
                        g_tok[seq[s] * D_ + i] += dx;
                        g_pos[s * D_ + i] += dx;
                    }
                }
            }
        }

        const float scale = lr / static_cast<float>(L);
        auto apply_grad = [&](std::vector<float>& w, const std::vector<float>& g) {
            for (size_t i = 0; i < w.size(); ++i) {
                w[i] -= scale * std::clamp(g[i], -5.0f, 5.0f);
            }
        };
        apply_grad(lm_head_, g_lm);
        apply_grad(w_v_, g_wv);
        apply_grad(tok_emb_, g_tok);
        apply_grad(pos_emb_, g_pos);

        return total_loss / static_cast<float>(L);
    }

    std::string generate(const Vocab& vocab, char start_char, int max_new) {
        std::vector<int> ctx = {vocab.char_to_id.at(start_char)};
        std::string out(1, start_char);
        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D_));

        for (int step = 0; step < max_new; ++step) {
            int begin = std::max(0, static_cast<int>(ctx.size()) - T_);
            int L = static_cast<int>(ctx.size()) - begin;
            int t = L - 1;

            std::vector<std::vector<float>> x(L, std::vector<float>(D_, 0.0f));
            for (int pos = 0; pos < L; ++pos) {
                int id = ctx[begin + pos];
                for (int d = 0; d < D_; ++d) {
                    x[pos][d] = tok_emb_[id * D_ + d] + pos_emb_[pos * D_ + d];
                }
            }

            std::vector<float> qt(D_, 0.0f);
            for (int o = 0; o < D_; ++o) {
                for (int i = 0; i < D_; ++i) {
                    qt[o] += x[t][i] * w_q_[i * D_ + o];
                }
            }

            std::vector<float> scores(L, 0.0f);
            std::vector<std::vector<float>> vs(L, std::vector<float>(D_, 0.0f));
            for (int s = 0; s < L; ++s) {
                float dot = 0.0f;
                for (int o = 0; o < D_; ++o) {
                    float ks = 0.0f;
                    for (int i = 0; i < D_; ++i) {
                        ks += x[s][i] * w_k_[i * D_ + o];
                        vs[s][o] += x[s][i] * w_v_[i * D_ + o];
                    }
                    dot += qt[o] * ks;
                }
                scores[s] = dot * inv_sqrt_d;
            }
            auto att = softmax(scores);

            std::vector<float> h(D_, 0.0f);
            for (int s = 0; s < L; ++s) {
                for (int d = 0; d < D_; ++d) {
                    h[d] += att[s] * vs[s][d];
                }
            }

            std::vector<float> logits(V_, 0.0f);
            for (int c = 0; c < V_; ++c) {
                for (int d = 0; d < D_; ++d) {
                    logits[c] += h[d] * lm_head_[d * V_ + c];
                }
            }
            auto probs = softmax(logits);
            int next_id = static_cast<int>(
                std::max_element(probs.begin(), probs.end()) - probs.begin());
            ctx.push_back(next_id);
            out.push_back(vocab.id_to_char[next_id]);
        }
        return out;
        
    }
        std::string complete(const Vocab& vocab, const std::string& prompt, int max_new) {
        std::vector<int> ctx;
        std::string out;
        for (char c : prompt) {
            if (vocab.char_to_id.contains(c)) {
                ctx.push_back(vocab.char_to_id.at(c));
                out.push_back(c);
            }
        }
        if (ctx.empty()) {
            ctx.push_back(0);
            out.push_back(vocab.id_to_char[0]);
        }

        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D_));
        for (int step = 0; step < max_new; ++step) {
            int begin = std::max(0, static_cast<int>(ctx.size()) - T_);
            int L = static_cast<int>(ctx.size()) - begin;
            int t = L - 1;

            std::vector<std::vector<float>> x(L, std::vector<float>(D_, 0.0f));
            for (int pos = 0; pos < L; ++pos) {
                int id = ctx[begin + pos];
                for (int d = 0; d < D_; ++d) {
                    x[pos][d] = tok_emb_[id * D_ + d] + pos_emb_[pos * D_ + d];
                }
            }

            std::vector<float> qt(D_, 0.0f);
            for (int o = 0; o < D_; ++o) {
                for (int i = 0; i < D_; ++i) qt[o] += x[t][i] * w_q_[i * D_ + o];
            }

            std::vector<float> scores(L, 0.0f);
            std::vector<std::vector<float>> vs(L, std::vector<float>(D_, 0.0f));
            for (int s = 0; s < L; ++s) {
                float dot = 0.0f;
                for (int o = 0; o < D_; ++o) {
                    float ks = 0.0f;
                    for (int i = 0; i < D_; ++i) {
                        ks += x[s][i] * w_k_[i * D_ + o];
                        vs[s][o] += x[s][i] * w_v_[i * D_ + o];
                    }
                    dot += qt[o] * ks;
                }
                scores[s] = dot * inv_sqrt_d;
            }
            auto att = softmax(scores);

            std::vector<float> h(D_, 0.0f);
            for (int s = 0; s < L; ++s) {
                for (int d = 0; d < D_; ++d) h[d] += att[s] * vs[s][d];
            }

            std::vector<float> logits(V_, 0.0f);
            for (int c = 0; c < V_; ++c) {
                for (int d = 0; d < D_; ++d) logits[c] += h[d] * lm_head_[d * V_ + c];
            }
            auto probs = softmax(logits);
            int next_id = static_cast<int>(
                std::max_element(probs.begin(), probs.end()) - probs.begin());
            ctx.push_back(next_id);
            out.push_back(vocab.id_to_char[next_id]);
        }
        return out;
    }


private:
    int V_, D_, T_;
    std::mt19937 rng_;
    std::vector<float> tok_emb_, pos_emb_, w_q_, w_k_, w_v_, lm_head_;
};

int main() {
    const std::string corpus =
        "sensor ok | temp 24c | speed 60km | lane safe\n"
        "sensor ok | temp 25c | speed 70km | lane safe\n"
        "sensor warn | temp 31c | speed 95km | brake now\n";

    Vocab vocab(corpus);
    constexpr int kCtx = 24;
    MicroGPT model(vocab.size(), 16, kCtx);

    std::vector<int> tokens;
    for (char c : corpus) {
        tokens.push_back(vocab.char_to_id[c]);
    }

    std::cout << std::fixed << std::setprecision(4);
    for (int epoch = 1; epoch <= 400; ++epoch) {
        float loss = 0.0f;
        int steps = 0;
        for (size_t i = 0; i + kCtx + 1 < tokens.size(); i += 4) {
            std::vector<int> chunk(tokens.begin() + i, tokens.begin() + i + kCtx + 1);
            loss += model.train_step(chunk, 0.05f);
            ++steps;
        }
        if (epoch == 1 || epoch % 100 == 0) {
            std::cout << "Epoch " << epoch << " | Loss: " << (loss / steps) << "\n";
        }
    }

     std::string prompt;
    std::cout << "\nEnter prompt: ";
    std::getline(std::cin, prompt);
    std::cout << "Completion: " << model.complete(vocab, prompt, 44) << "\n";

    return 0;
}
