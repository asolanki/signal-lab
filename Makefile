.DEFAULT_GOAL := help
CC ?= cc
CXX ?= c++
CFLAGS ?= -O3
WARN := -Wall -Wextra -Werror
INCLUDE := -Iocean/rally
SIM := ocean/rally/sim.h ocean/rally/road.h
WASM_CC ?= uv run --no-project --with ziglang==0.14.1 python -m ziglang cc -target wasm32-wasi
EXPORTS := reset step frame_ptr map_ptr rays_ptr road_ptr obs_ptr road_points stage_length
THREE := web/vendor/three
THREE_TAR := build/alpine/three.tgz
CHECKPOINT ?= checkpoints/power/solo-180kw.pt
PORT ?= 8090
PUFFER_REV := 64e45702080a4fd60873ba0fbd0de6f08a16520b
PUFFER_URL := https://raw.githubusercontent.com/PufferAI/PufferLib/$(PUFFER_REV)
OCEAN_HEADERS := build/include/pufferenv.h build/include/ini.h build/include/raylib.h

.PHONY: help native web demo rally export-driver trace check check-ocean check-policy ocean
help:
	@echo 'make rally        Watch the learned driver at http://127.0.0.1:$(PORT)/rally.html'
	@echo 'make export-driver  Replace web/alpine/driver.json from CHECKPOINT=$(CHECKPOINT)'
	@echo 'make demo         Build the browser demo and serve it on localhost:$(PORT) (uv)'
	@echo 'make native       Build the C batch library; then uv run train.py --help'
	@echo 'make trace        Walk through the replay driver’s first decision'
	@echo 'make check        Test physics, sensors, packet timing and episode boundaries'
	@echo 'make check-ocean  Exercise the Ocean adapter against pinned PufferLib headers'
	@echo 'make check-policy Test driver visibility and delayed PPO credit (uv)'
	@echo 'make ocean PUFFER_DIR=...  Link into a PufferLib 5.0 source tree, then build'
	@echo '  there with ./build.sh rally and run ./puffer train (CUDA).'

build build/include:
	mkdir -p $@

native: build/librally.so
build/librally.so: src/batch.c $(SIM) | build
	$(CC) $(CFLAGS) -std=c11 $(WARN) $(INCLUDE) -fPIC -shared $< -o $@ -lm

web: web/rally.wasm
web/rally.wasm: src/web.c $(SIM) Makefile
	$(WASM_CC) -std=c11 -O3 -mexec-model=reactor -Wl,--strip-all $(INCLUDE) \
		$(foreach name,$(EXPORTS),-Wl,--export=$(name)) $< -o $@

export-driver: native
	uv run export_driver.py $(CHECKPOINT) web/alpine/driver.json $(if $(CAR),--car $(CAR))

$(THREE_TAR): | build
	mkdir -p $(@D)
	curl -fsSL https://registry.npmjs.org/three/-/three-0.180.0.tgz -o $@.partial
	mv $@.partial $@

$(THREE)/build/three.module.min.js: $(THREE_TAR)
	echo 'ad66d724565ee29a2467277fa84daa5ed0211d6b8d446e9ef29f6bae0cd14144  $<' | shasum -a 256 -c -
	mkdir -p $(THREE)
	tar -xzf $< --strip-components=1 -C $(THREE) package/LICENSE \
		package/build/three.module.min.js package/build/three.core.min.js \
		package/examples/jsm/utils/BufferGeometryUtils.js
	touch $@

rally: $(THREE)/build/three.module.min.js
rally demo: web
	@echo 'Open http://127.0.0.1:$(PORT)/$(if $(filter rally,$@),rally.html)'
	python3 -m http.server $(PORT) --bind 127.0.0.1 --directory web

trace: native
	uv run trace_driver.py

check-policy: native
	uv run python -m unittest discover -s tests

check: build/test
	./build/test
build/test: tests/sim.c src/batch.c $(SIM) | build
	$(CC) $(CFLAGS) -std=c11 $(WARN) $(INCLUDE) $< -o $@ -lm

# The adapter is compiled as both C (standalone player) and C++ (native trainer).
ifeq ($(shell uname -s),Darwin)
DEAD_STRIP := -Wl,-dead_strip
else
DEAD_STRIP := -Wl,--gc-sections
endif
check-ocean: $(OCEAN_HEADERS)
	$(CXX) -x c++ -std=c++17 -Ibuild/include $(INCLUDE) -fsyntax-only tests/ocean.c
	$(CC) -std=c11 -O2 -ffunction-sections -Ibuild/include $(INCLUDE) tests/ocean.c \
		$(DEAD_STRIP) -lm -o build/ocean
	./build/ocean
build/include/raylib.h: | build/include
	curl -fsSL https://raw.githubusercontent.com/raysan5/raylib/5.5/src/raylib.h -o $@
build/include/%.h: | build/include
	curl -fsSL $(PUFFER_URL)/src/$*.h -o $@

ocean:
	@test -n "$(PUFFER_DIR)" && test -f "$(PUFFER_DIR)/src/pufferenv.h" || { echo 'Set PUFFER_DIR to a PufferLib 5.0 checkout.'; exit 1; }
	@for path in ocean/rally config/rally.ini; do \
		target="$(PUFFER_DIR)/$$path"; src="$(CURDIR)/$$path"; \
		if [ ! "$$src" -ef "$$target" ]; then \
			test ! -e "$$target" && ln -s "$$src" "$$target" || exit 1; \
		fi; \
	done
