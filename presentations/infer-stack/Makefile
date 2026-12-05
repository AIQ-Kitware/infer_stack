.PHONY: all

all: node_modules/.presentation-dependencies
	npm run pdf

node_modules/.presentation-dependencies: package.json package-lock.json
	npm ci
	touch $@
