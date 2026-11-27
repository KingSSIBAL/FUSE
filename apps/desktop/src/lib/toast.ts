import { notifications } from '@mantine/notifications';

const emit = (color: string, title: string, description?: string, duration = 4000, id?: string, onClick?: () => void): string =>
  notifications.show({ ...(id ? { id } : {}), ...(onClick ? { onClick } : {}), color, title, message: description ?? '', autoClose: duration });

const stripJobPrefix = (msg: string): string =>
  msg.replace(/^Job\s+[0-9a-f-]{8,}\s+(?:completed successfully|failed:\s*|was cancelled\s*)/i, '').trim() || msg;

export const showToast = {
  success: (message: string) => emit('teal', message, undefined, 4000),
  error: (message: string, description?: string) => emit('red', message, description, 6500),
  warning: (message: string, description?: string) => emit('orange', message, description, 4500),
  info: (message: string, description?: string) => emit('blue', message, description, 3500),
  job: (jobId: string, status: 'done' | 'completed' | 'failed' | 'cancelled' | 'interrupted', message: string, onClick?: () => void) => {
    const toastId = jobId.startsWith('job-') ? jobId : `job-${jobId}`, clean = stripJobPrefix(message);
    if (status === 'done' || status === 'completed') return emit('teal', `Task completed: ${clean}`, undefined, 3000, toastId, onClick);
    if (status === 'failed') return emit('red', `Task failed: ${clean}`, undefined, 6500, toastId, onClick);
    if (status === 'interrupted') return emit('orange', `Task interrupted: ${clean}`, undefined, 4000, toastId, onClick);
    return emit('orange', `Task cancelled: ${clean}`, undefined, 3500, toastId, onClick);
  },
};
