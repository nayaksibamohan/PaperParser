# Multi-stage build: compile the SPA, then serve the static output via
# nginx. This container has zero knowledge of the backend beyond
# VITE_API_BASE_URL baked in at build time - see the plan's "separate
# module" note: no shared imports, no reverse-proxy coupling to the api
# service, just a configurable HTTP endpoint the built JS calls at runtime.

FROM node:20-alpine AS build
WORKDIR /app
COPY package*.json ./
RUN npm install
COPY . .
ARG VITE_API_BASE_URL
ENV VITE_API_BASE_URL=${VITE_API_BASE_URL}
RUN npm run build

FROM nginx:alpine
COPY --from=build /app/dist /usr/share/nginx/html
COPY nginx.conf /etc/nginx/conf.d/default.conf
EXPOSE 80
