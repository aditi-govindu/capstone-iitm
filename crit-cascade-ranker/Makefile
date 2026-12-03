.PHONY: build smoke test download prepare encode train eval shell

IMAGE ?= crit-ranker:cpu
DOMAINS ?= video

build:
	docker compose build

smoke:
	docker compose run --rm ranker smoke

test:
	docker compose run --rm --entrypoint pytest ranker -q

download:
	docker compose run --rm ranker download --domains $(DOMAINS)

prepare:
	docker compose run --rm ranker prepare --domains $(DOMAINS)

encode:
	docker compose run --rm ranker encode

train:
	docker compose run --rm ranker train-stage1
	docker compose run --rm ranker train-stage2

eval:
	docker compose run --rm ranker evaluate --target chain
	docker compose run --rm ranker evaluate --target images

shell:
	docker compose run --rm --entrypoint /bin/bash ranker
