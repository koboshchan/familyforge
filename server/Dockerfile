FROM golang:1.23-alpine AS builder
WORKDIR /src
COPY go.mod go.sum *.go ./
RUN go test -v ./... && CGO_ENABLED=0 GOOS=linux go build -trimpath -ldflags="-s -w" -o /out/familyforge-server .

FROM alpine:latest
RUN apk add --no-cache ca-certificates && mkdir -p /data
COPY --from=builder /out/familyforge-server /usr/local/bin/familyforge-server
ENV FAMILYFORGE_BLOB_DIR=/var/lib/familyforge
VOLUME ["/data", "/var/lib/familyforge"]
EXPOSE 18379
HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
  CMD wget -qO- http://127.0.0.1:18379/health | grep -qx ok || exit 1
ENTRYPOINT ["/usr/local/bin/familyforge-server"]
CMD ["-listen", "0.0.0.0:18379", "-state", "/data/hall.json", "-v2-state", "/data/forge_v2_state.json", "-lease-ttl", "900", "-auto-wave=true"]
