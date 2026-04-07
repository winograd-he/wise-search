package he

import (
	"bufio"
	"bytes"
	"os"
	"runtime"
	"strconv"
	"strings"
)

type RuntimeStats struct {
	StartRSSKiB               uint64 `json:"start_rss_kib"`
	StartSwapKiB              uint64 `json:"start_swap_kib"`
	StartMemoryKiB            uint64 `json:"start_memory_kib"`
	StartGoAllocKiB           uint64 `json:"start_go_alloc_kib"`
	PeakRSSKiB                uint64 `json:"peak_rss_kib"`
	PeakSwapKiB               uint64 `json:"peak_swap_kib"`
	PeakMemoryKiB             uint64 `json:"peak_memory_kib"`
	PeakGoAllocKiB            uint64 `json:"peak_go_alloc_kib"`
	PeakGoSysKiB              uint64 `json:"peak_go_sys_kib"`
	CurrentManagedCiphertexts int    `json:"current_managed_ciphertexts"`
	PeakManagedCiphertexts    int    `json:"peak_managed_ciphertexts"`
	CurrentManagedPlaintexts  int    `json:"current_managed_plaintexts"`
	PeakManagedPlaintexts     int    `json:"peak_managed_plaintexts"`
}

func maxUint64(a, b uint64) uint64 {
	if a > b {
		return a
	}
	return b
}

func readProcessMemoryKiB() (rssKiB uint64, swapKiB uint64) {
	data, err := os.ReadFile("/proc/self/status")
	if err != nil {
		return 0, 0
	}
	scanner := bufio.NewScanner(bytes.NewReader(data))
	for scanner.Scan() {
		line := scanner.Text()
		switch {
		case strings.HasPrefix(line, "VmRSS:"):
			fields := strings.Fields(line)
			if len(fields) >= 2 {
				if value, err := strconv.ParseUint(fields[1], 10, 64); err == nil {
					rssKiB = value
				}
			}
		case strings.HasPrefix(line, "VmSwap:"):
			fields := strings.Fields(line)
			if len(fields) >= 2 {
				if value, err := strconv.ParseUint(fields[1], 10, 64); err == nil {
					swapKiB = value
				}
			}
		}
	}
	return rssKiB, swapKiB
}

func (ctx *Context) resetRuntimeStats() {
	rssKiB, swapKiB := readProcessMemoryKiB()
	var mem runtime.MemStats
	runtime.ReadMemStats(&mem)
	ctx.updateManagedCounts()
	ctx.rtMu.Lock()
	ctx.runtimeStats = RuntimeStats{
		StartRSSKiB:     rssKiB,
		StartSwapKiB:    swapKiB,
		StartMemoryKiB:  rssKiB + swapKiB,
		StartGoAllocKiB: mem.Alloc / 1024,
		PeakRSSKiB:      rssKiB,
		PeakSwapKiB:     swapKiB,
		PeakMemoryKiB:   rssKiB + swapKiB,
		PeakGoAllocKiB:  mem.Alloc / 1024,
		PeakGoSysKiB:    mem.Sys / 1024,
	}
	ctx.rtMu.Unlock()
}

func (ctx *Context) runtimeStatsSnapshot() RuntimeStats {
	ctx.rtMu.Lock()
	defer ctx.rtMu.Unlock()
	return ctx.runtimeStats
}

func (ctx *Context) updateManagedCounts() {
	ctx.ctMu.RLock()
	currentCiphertexts := len(ctx.ciphertexts)
	ctx.ctMu.RUnlock()
	ctx.ptMu.RLock()
	currentPlaintexts := len(ctx.plaintexts)
	ctx.ptMu.RUnlock()

	ctx.rtMu.Lock()
	defer ctx.rtMu.Unlock()
	ctx.runtimeStats.CurrentManagedCiphertexts = currentCiphertexts
	if currentCiphertexts > ctx.runtimeStats.PeakManagedCiphertexts {
		ctx.runtimeStats.PeakManagedCiphertexts = currentCiphertexts
	}
	ctx.runtimeStats.CurrentManagedPlaintexts = currentPlaintexts
	if currentPlaintexts > ctx.runtimeStats.PeakManagedPlaintexts {
		ctx.runtimeStats.PeakManagedPlaintexts = currentPlaintexts
	}
}

func (ctx *Context) observeRuntimeStats() {
	rssKiB, swapKiB := readProcessMemoryKiB()
	var mem runtime.MemStats
	runtime.ReadMemStats(&mem)
	ctx.updateManagedCounts()

	ctx.rtMu.Lock()
	defer ctx.rtMu.Unlock()
	ctx.runtimeStats.PeakRSSKiB = maxUint64(ctx.runtimeStats.PeakRSSKiB, rssKiB)
	ctx.runtimeStats.PeakSwapKiB = maxUint64(ctx.runtimeStats.PeakSwapKiB, swapKiB)
	ctx.runtimeStats.PeakMemoryKiB = maxUint64(ctx.runtimeStats.PeakMemoryKiB, rssKiB+swapKiB)
	ctx.runtimeStats.PeakGoAllocKiB = maxUint64(ctx.runtimeStats.PeakGoAllocKiB, mem.Alloc/1024)
	ctx.runtimeStats.PeakGoSysKiB = maxUint64(ctx.runtimeStats.PeakGoSysKiB, mem.Sys/1024)
}

func (ctx *Context) ResetRuntimeStats() map[string]any {
	ctx.resetRuntimeStats()
	stats := ctx.runtimeStatsSnapshot()
	return map[string]any{
		"start_rss_kib":               stats.StartRSSKiB,
		"start_swap_kib":              stats.StartSwapKiB,
		"start_memory_kib":            stats.StartMemoryKiB,
		"start_go_alloc_kib":          stats.StartGoAllocKiB,
		"peak_rss_kib":                stats.PeakRSSKiB,
		"peak_swap_kib":               stats.PeakSwapKiB,
		"peak_memory_kib":             stats.PeakMemoryKiB,
		"peak_rss_delta_kib":          stats.PeakRSSKiB - stats.StartRSSKiB,
		"peak_swap_delta_kib":         stats.PeakSwapKiB - stats.StartSwapKiB,
		"peak_memory_delta_kib":       stats.PeakMemoryKiB - stats.StartMemoryKiB,
		"peak_go_alloc_kib":           stats.PeakGoAllocKiB,
		"peak_go_alloc_delta_kib":     stats.PeakGoAllocKiB - stats.StartGoAllocKiB,
		"peak_go_sys_kib":             stats.PeakGoSysKiB,
		"current_managed_ciphertexts": stats.CurrentManagedCiphertexts,
		"peak_managed_ciphertexts":    stats.PeakManagedCiphertexts,
		"current_managed_plaintexts":  stats.CurrentManagedPlaintexts,
		"peak_managed_plaintexts":     stats.PeakManagedPlaintexts,
	}
}

func (ctx *Context) GetRuntimeStats() map[string]any {
	ctx.observeRuntimeStats()
	stats := ctx.runtimeStatsSnapshot()
	return map[string]any{
		"start_rss_kib":               stats.StartRSSKiB,
		"start_swap_kib":              stats.StartSwapKiB,
		"start_memory_kib":            stats.StartMemoryKiB,
		"start_go_alloc_kib":          stats.StartGoAllocKiB,
		"peak_rss_kib":                stats.PeakRSSKiB,
		"peak_swap_kib":               stats.PeakSwapKiB,
		"peak_memory_kib":             stats.PeakMemoryKiB,
		"peak_rss_delta_kib":          stats.PeakRSSKiB - stats.StartRSSKiB,
		"peak_swap_delta_kib":         stats.PeakSwapKiB - stats.StartSwapKiB,
		"peak_memory_delta_kib":       stats.PeakMemoryKiB - stats.StartMemoryKiB,
		"peak_go_alloc_kib":           stats.PeakGoAllocKiB,
		"peak_go_alloc_delta_kib":     stats.PeakGoAllocKiB - stats.StartGoAllocKiB,
		"peak_go_sys_kib":             stats.PeakGoSysKiB,
		"current_managed_ciphertexts": stats.CurrentManagedCiphertexts,
		"peak_managed_ciphertexts":    stats.PeakManagedCiphertexts,
		"current_managed_plaintexts":  stats.CurrentManagedPlaintexts,
		"peak_managed_plaintexts":     stats.PeakManagedPlaintexts,
	}
}
