package he

import "sync"

type Registry struct {
	mu       sync.RWMutex
	nextID   uint64
	contexts map[uint64]*Context
}

func NewRegistry() *Registry {
	return &Registry{
		nextID:   1,
		contexts: make(map[uint64]*Context),
	}
}

func (r *Registry) Store(ctx *Context) uint64 {
	r.mu.Lock()
	defer r.mu.Unlock()

	handle := r.nextID
	r.nextID++
	r.contexts[handle] = ctx
	return handle
}

func (r *Registry) Get(handle uint64) (*Context, bool) {
	r.mu.RLock()
	defer r.mu.RUnlock()

	ctx, ok := r.contexts[handle]
	return ctx, ok
}

func (r *Registry) Delete(handle uint64) (*Context, bool) {
	r.mu.Lock()
	defer r.mu.Unlock()

	ctx, ok := r.contexts[handle]
	if !ok {
		return nil, false
	}
	delete(r.contexts, handle)
	return ctx, true
}
