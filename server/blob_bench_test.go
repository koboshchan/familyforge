package main

import (
	"encoding/binary"
	"sync/atomic"
	"testing"
)

// Use the same benchmark against the legacy store and SQLite on the
// deployment filesystems. Each operation uploads a distinct n=500 layout.
func BenchmarkBlobUpload(b *testing.B) {
	bs := NewBlobStore(b.TempDir())
	if closer, ok := any(bs).(interface{ Close() }); ok {
		b.Cleanup(closer.Close)
	}
	var seq atomic.Uint64
	b.SetBytes(12000)
	b.ResetTimer()
	b.RunParallel(func(pb *testing.PB) {
		raw := make([]byte, 12000)
		for pb.Next() {
			binary.LittleEndian.PutUint64(raw, seq.Add(1))
			if _, err := bs.Put(raw); err != nil {
				b.Error(err)
				return
			}
		}
	})
}
