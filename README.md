# micro-gpt-cpp-build-your-own-ai

Build your own character-level causal self-attention language model from scratch in pure C++20 with zero ML libraries.

## How It Works
- **Character Vocabulary (`Vocab`)**: Maps raw characters from your training corpus to integer token IDs.
- **Token & Positional Embeddings**: Combines token identity with sequence position inside a fixed context window.
- **Causal Self-Attention (`Q`, `K`, `V`)**: Computes scaled dot-product attention masked to past and current tokens only.
- **Accumulated & Clipped Gradients**: Accumulates gradients across the sequence and applies `std::clamp` before updating weights.

## Repository Structure
```text
micro-gpt-cpp-build-your-own-ai/
├── src/
│   └── main.cpp
├── CMakeLists.txt
├── LICENSE
├── .gitignore
└── README.md
```

## Build & Run

### Using g++
```bash
g++ -std=c++20 -O2 src/main.cpp -o micro_gpt
./micro_gpt
```

### Using CMake
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/micro_gpt
```

## Sample Output
```text
Epoch 1 | Loss: 3.3273
Epoch 100 | Loss: 2.4063
Epoch 200 | Loss: 1.8509
Epoch 300 | Loss: 1.4319
Epoch 400 | Loss: 1.4303

Generated sample:
seafns weearnrn ookrk | | | t t |mpempmpmpm1c
```

## License
Released under the [MIT License](LICENSE).
