import { describe, expect, test } from 'bun:test';
import { Type } from 'typebox';
import { Value } from 'typebox/value';
import { manifest } from '../src/manifest';

describe('manifest schemas are typebox 1.x', () => {
	test('top-level settings', () => {
		expect(Type.IsObject(manifest.settings)).toBe(true);
	});

	test('every tool input', () => {
		for (const [name, tool] of Object.entries(manifest.tools ?? {})) {
			expect({
				isTypebox:
					Type.IsObject(tool.input) || Type.IsUnion(tool.input),
				tool: name
			}).toEqual({ isTypebox: true, tool: name });
		}
	});

	test('every implementation settings schema', () => {
		for (const implementation of manifest.implements ?? []) {
			expect({
				contract: implementation.contract,
				isTypebox: Type.IsObject(implementation.settings)
			}).toEqual({
				contract: implementation.contract,
				isTypebox: true
			});
		}
	});

	test('vector-store settings apply the pinecone provider default', () => {
		const vectorStore = manifest.implements?.find(
			(implementation) => implementation.contract === 'rag/vector-store'
		);
		if (vectorStore?.settings === undefined) {
			throw new Error('rag/vector-store settings are missing');
		}
		expect(
			Value.Default(vectorStore.settings, {
				indexName: 'content',
				vector: { dimensions: 1536 }
			})
		).toEqual({
			indexName: 'content',
			vector: { dimensions: 1536, provider: 'pinecone' }
		});
	});
});
