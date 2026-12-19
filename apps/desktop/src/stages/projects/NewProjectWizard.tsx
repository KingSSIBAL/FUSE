import React, { useEffect, useRef, useState } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import { z } from 'zod';
import { useForm } from '@mantine/form';
import { zodResolver } from 'mantine-form-zod-resolver';
import { Button, Group, Modal, NumberInput, Radio, Stack, Text, TextInput } from '@mantine/core';
import { ArrowLeft, ArrowRight, Check, Folder } from 'lucide-react';
import { open } from '@tauri-apps/plugin-dialog';
import { isApiError, unwrap } from '@/api/client';
import { createProjectApiV1ProjectsCreatePost, updateProjectSettingsApiV1ProjectsSettingsPut } from '@/api/generated/endpoints';
import { useEngine } from '@/context/EngineContext';
import { showToast } from '@/lib/toast';
import { clampSeed, useUIStore, type LinkMode, type ProjectMetadata } from '@/state/useUIStore';
import {
  activateWorkspace,
  getStoredReviewer,
  LINK_MODES,
  sanitizeFolderSlug,
  syncReviewer,
} from './projectHelpers';

export interface NewProjectWizardProps {
  isOpen: boolean;
  onClose: () => void;
}

const STEP_TITLES = ['Name & Workspace Directory', 'Select Entity Link Mode', 'Clerical Reviewer & Storage'];

const NewProjectSchema = z.object({
  name: z.string().trim().min(1, 'Please enter a project name.'),
  path: z.string(),
  linkMode: z.enum(['dedupe_only', 'link_only', 'link_and_dedupe']),
  reviewer: z.string(),
  seed: z.number().int().min(0).max(2147483647),
});

export function NewProjectWizard({ isOpen, onClose }: NewProjectWizardProps): React.JSX.Element {
  const { client } = useEngine();
  const queryClient = useQueryClient();
  const [step, setStep] = useState(1);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const form = useForm<{
    name: string;
    path: string;
    linkMode: LinkMode;
    reviewer: string;
    seed: number;
  }>({
    initialValues: {
      name: '',
      path: '',
      linkMode: 'dedupe_only',
      reviewer: getStoredReviewer(),
      seed: 42,
    },
    validate: zodResolver(NewProjectSchema),
  });
  const formRef = useRef(form);
  const wasOpenRef = useRef(false);
  formRef.current = form;

  useEffect(() => {
    if (isOpen && !wasOpenRef.current) {
      const stored = getStoredReviewer();
      if (stored) formRef.current.setFieldValue('reviewer', stored);
    }
    wasOpenRef.current = isOpen;
  }, [isOpen]);

  const handleClose = () => {
    setStep(1);
    form.reset();
    onClose();
  };

  const handleBrowse = async () => {
    try {
      const sel = await open({ directory: true, multiple: false, title: 'Choose Empty or New Project Folder' });
      if (typeof sel === 'string') form.setFieldValue('path', sel);
    } catch {
      form.setFieldValue('path', `C:/FUSE_Projects/${sanitizeFolderSlug(form.values.name || 'new_project')}`);
    }
  };

  const handleFinish = async () => {
    const parsed = NewProjectSchema.safeParse(form.values);
    if (!parsed.success) {
      showToast.error(parsed.error.issues[0]?.message ?? 'Please enter a project name.');
      return;
    }
    const vals = parsed.data;
    setIsSubmitting(true);
    let id = `proj_${String(Date.now())}`;
    let path = vals.path.trim() || `projects/${sanitizeFolderSlug(vals.name)}`;
    let settingsSaved = true;
    try {
      if (client) {
        const res = unwrap(
          await createProjectApiV1ProjectsCreatePost({ name: vals.name, path, description: '' }, { client }),
        );
        if (typeof res?.id === 'string') id = res.id;
        if (typeof res?.path === 'string' && res.path.trim()) path = res.path.trim();
        await updateProjectSettingsApiV1ProjectsSettingsPut(
          {
            link_mode: vals.linkMode,
            ...(vals.reviewer.trim() ? { default_reviewer: vals.reviewer.trim() } : {}),
            ...(vals.seed !== 42 ? { seed: vals.seed } : {}),
          },
          { client },
        ).catch(() => {
          settingsSaved = false;
          showToast.warning('Project created, but link mode could not be saved.');
        });
      }
      const proj: ProjectMetadata = {
        id,
        name: vals.name,
        path,
        linkMode: vals.linkMode,
        seed: settingsSaved ? vals.seed : 42,
        activeModelVersion: null,
        isModelApplied: false,
        hasSources: false,
        isProfiled: false,
        isNormalized: false,
        hasModel: false,
        hasPredictions: false,
        hasClusters: false,
        labelCount: 0,
      };
      activateWorkspace(queryClient, proj);
      syncReviewer(vals.reviewer);
      showToast.success(`Project "${proj.name}" created successfully.`);
      handleClose();
    } catch (err: unknown) {
      if (isApiError(err) && err.code === 'PROJECT_DIR_NOT_EMPTY') setStep(1);
      showToast.problem('Failed to create project', err);
    } finally {
      setIsSubmitting(false);
    }
  };

  const finishRef = useRef(handleFinish);
  finishRef.current = handleFinish;
  useEffect(() => {
    if (!isOpen || step !== 3 || isSubmitting) return;
    const onSave = (e: Event) => {
      const modal = useUIStore.getState().activeModal;
      if (modal !== null && modal !== 'new_project') return;
      e.preventDefault();
      void finishRef.current();
    };
    window.addEventListener('fuse:save-active', onSave);
    return () => {
      window.removeEventListener('fuse:save-active', onSave);
    };
  }, [isOpen, step, isSubmitting]);

  return (
    <Modal
      opened={isOpen}
      onClose={handleClose}
      title={
        <Text fw={700} size="sm">
          {`Step ${String(step)} of 3 — ${STEP_TITLES[step - 1] ?? ''}`}
        </Text>
      }
      centered
    >
      <Stack gap="sm">
        {step === 1 && (
          <>
            <TextInput
              label="Project Name"
              placeholder="e.g. Customer Master Dedupe"
              size="xs"
              {...form.getInputProps('name')}
            />
            <Group gap="xs" align="flex-end">
              <TextInput
                label="Project Folder"
                description="Empty or new folder; leave blank for default."
                placeholder="Select or enter folder path..."
                size="xs"
                className="flex-1"
                classNames={{ input: 'font-mono' }}
                {...form.getInputProps('path')}
              />
              <Button
                size="xs"
                variant="default"
                leftSection={<Folder className="w-3.5 h-3.5" />}
                onClick={() => void handleBrowse()}
              >
                Browse
              </Button>
            </Group>
          </>
        )}
        {step === 2 && (
          <Radio.Group
            value={form.values.linkMode}
            onChange={(v) => form.setFieldValue('linkMode', v as LinkMode)}
            aria-label="Entity Link Mode"
          >
            <Stack gap="xs">
              {LINK_MODES.map((m) => (
                <Radio key={m.id} value={m.id} label={m.title} description={m.desc} size="xs" />
              ))}
            </Stack>
          </Radio.Group>
        )}
        {step === 3 && (
          <>
            <TextInput
              label="Default Reviewer Handle"
              placeholder="e.g. Analyst"
              size="xs"
              {...form.getInputProps('reviewer')}
            />
            <NumberInput
              label="Random Sampling Seed"
              description="Master seed for sampling, active learning, and model training"
              size="xs"
              min={0}
              max={2147483647}
              allowDecimal={false}
              aria-label="Random Sampling Seed"
              value={form.values.seed}
              onChange={(val) =>
                form.setFieldValue('seed', typeof val === 'number' && Number.isFinite(val) ? clampSeed(val) : 42)
              }
            />
          </>
        )}
        <Group justify="space-between" pt="xs">
          <Button
            variant="subtle"
            size="xs"
            leftSection={<ArrowLeft className="w-3.5 h-3.5" />}
            disabled={step === 1 || isSubmitting}
            onClick={() => setStep((s) => Math.max(1, s - 1))}
          >
            Back
          </Button>
          {step < 3 ? (
            <Button
              size="xs"
              rightSection={<ArrowRight className="w-3.5 h-3.5" />}
              disabled={step === 1 && !form.values.name.trim()}
              onClick={() => setStep((s) => s + 1)}
            >
              Continue
            </Button>
          ) : (
            <Button
              size="xs"
              rightSection={<Check className="w-3.5 h-3.5" />}
              loading={isSubmitting}
              onClick={() => void handleFinish()}
            >
              Create Workspace
            </Button>
          )}
        </Group>
      </Stack>
    </Modal>
  );
}
