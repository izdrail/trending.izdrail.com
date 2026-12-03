<script setup lang="ts">
import { ref } from 'vue';
import { useRoute, useRouter } from 'vue-router';
import { useAuthStore } from '../stores/auth';
import { ApiError } from '../api/client';

const auth = useAuthStore();
const router = useRouter();
const route = useRoute();
const username = ref('');
const password = ref('');
const error = ref('');
const busy = ref(false);

async function submit() {
  error.value = '';
  busy.value = true;
  try {
    await auth.login(username.value.trim(), password.value);
    const next = typeof route.query.next === 'string' && route.query.next.startsWith('/') && !route.query.next.startsWith('//') ? route.query.next : '/';
    await router.replace(next);
  } catch (e) {
    error.value = e instanceof ApiError ? e.message : 'Could not sign in. Try again.';
    password.value = '';
  } finally {
    busy.value = false;
  }
}
</script>

<template>
  <div class="min-h-screen flex items-center justify-center p-4">
    <form class="glass-card w-full max-w-sm space-y-4" @submit.prevent="submit" aria-labelledby="login-title">
      <div>
        <h1 id="login-title" class="text-2xl font-black"><span class="gradient-text">Trending</span></h1>
        <p class="text-xs text-white/40 mt-1">Sign in to continue</p>
      </div>
      <div>
        <label for="login-user" class="text-xs font-bold text-white/60">Username</label>
        <input id="login-user" v-model="username" class="input mt-1" autocomplete="username" autocapitalize="none" required autofocus />
      </div>
      <div>
        <label for="login-pass" class="text-xs font-bold text-white/60">Password</label>
        <input id="login-pass" v-model="password" type="password" class="input mt-1" autocomplete="current-password" required />
      </div>
      <p v-if="error" class="text-sm text-red-300" role="alert">{{ error }}</p>
      <button type="submit" class="btn-primary w-full" :disabled="busy">{{ busy ? 'Signing in…' : 'Sign in' }}</button>
    </form>
  </div>
</template>
