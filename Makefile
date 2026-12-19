# PROJECT LUMEN AI — convenience targets. Every target does real work; none of them
# hide a failure (no `|| true` anywhere).
BUILD ?= build
CMAKE ?= cmake
CLI   := $(BUILD)/lumen_cli
TESTS := $(BUILD)/tests/lumen_tests
CORPUS ?= data/sample/tinyshakespeare.txt
RUN    ?= runs/micro

.PHONY: all build test engine-test python-test bench experiment tokenizer train sample quantize clean android

all: build

build:
	$(CMAKE) -S core -B $(BUILD) -DCMAKE_BUILD_TYPE=Release
	$(CMAKE) --build $(BUILD) -j

test: engine-test python-test

engine-test: build
	cd $(BUILD) && ./tests/lumen_tests

python-test:
	cd python && python3 -m pytest

bench: build
	./$(CLI) bench --matmul 128 --iters 5

tokenizer: build
	./$(CLI) tokenizer --corpus $(CORPUS) --vocab 512 --dir $(RUN)

train: build
	./$(CLI) train --dir $(RUN) --corpus $(CORPUS) \
	  --d-model 64 --heads 4 --layers 2 --steps 600 --batch 16 --seq 64 --lr 3e-3

sample: build
	./$(CLI) sample --dir $(RUN) --prompt "ROMEO:" --tokens 300

quantize: build
	./$(CLI) quantize --dir $(RUN) --bits 8

experiment: build
	python3 research/run_experiment.py --run $(RUN)

android:
	@echo "The Android build needs a JDK 17 + Android SDK (platform 34, NDK 26.1)."
	@echo "This environment has neither, so no APK can be produced here."
	@echo "On a workstation:  cd android && ./gradlew :app:assembleDebug"
	@exit 1

clean:
	rm -rf $(BUILD)
