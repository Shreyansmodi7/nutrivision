import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, test, vi } from 'vitest'
import App from './App'

function mockSuccessResponse() {
  return {
    status: 'ok',
    prediction: {
      food_name: 'Pizza',
      confidence: 78.2,
      top_predictions: [
        { food_name: 'Pizza', confidence: 78.2 },
        { food_name: 'Burger', confidence: 11.3 },
        { food_name: 'Pasta Alfredo', confidence: 6.1 },
      ],
      model_type: 'Transfer Learning Checkpoint',
      input_shape: '224x224x3',
      low_confidence: false,
      confidence_note: 'Prediction confidence is acceptable for research-grade estimation.',
    },
    nutrition: {
      calories: 532.0,
      protein_g: 22.0,
      carbs_g: 66.0,
      fat_g: 20.0,
      fiber_g: 4.0,
      serving_size_g: 200,
      protein_calories_pct: 16.5,
      carbs_calories_pct: 49.6,
      fat_calories_pct: 33.9,
    },
    oil_analysis: {
      estimated_oil_grams: 8.2,
      oil_level: 'Moderate',
      oil_level_color: '#eab308',
      oil_calorie_percentage: 13.8,
      cooking_oil_factor: 30,
      cooking_method: 'baked',
      uncertainty_label: 'Medium uncertainty',
      uncertainty_color: '#eab308',
      uncertainty_score: 0.61,
      image_analysis: { visual_oil_score: 0.54 },
      analysis_method: 'Hybrid (visual cues + cooking prior + fat profile)',
    },
    health_classification: {
      classification: 'Moderate',
      color: '#eab308',
      emoji: '🟡',
      score: 1.5,
      max_score: 8.0,
      positive_factors: ['Adequate protein'],
      concern_factors: ['High calorie load per serving'],
    },
    portion_recommendation: {
      portion_control_helpful: true,
      current_serving_g: 200,
      suggested_serving_g: 150,
      current_calories: 532.0,
      suggested_calories: 399.0,
      calorie_savings: 133.0,
      recommendations: ['Slight portion reduction can improve calorie balance.'],
    },
    daily_value_percentages: {
      calories_pct: 26.6,
      protein_pct: 44.0,
      carbs_pct: 22.0,
      fat_pct: 30.8,
      fiber_pct: 16.0,
    },
    meta: {
      model_version: 'test-v1',
      estimation_version: 'hybrid-v1',
      disclaimer: 'Research estimation tool only.',
      methodology: ['Step A', 'Step B'],
    },
  }
}

describe('App', () => {
  afterEach(() => {
    globalThis.fetch = undefined
  })

  test('renders upload state', () => {
    render(<App />)
    expect(screen.getByText(/Analyze Your/i)).toBeInTheDocument()
    expect(screen.getByText(/Drop your food image here/i)).toBeInTheDocument()
  })

  test('renders result dashboard after successful analysis', async () => {
    globalThis.fetch = vi.fn().mockResolvedValue({
      json: async () => mockSuccessResponse(),
    })

    const { container } = render(<App />)
    const input = container.querySelector('input[type="file"]')
    const file = new File(['dummy'], 'food.jpg', { type: 'image/jpeg' })

    fireEvent.change(input, { target: { files: [file] } })
    fireEvent.click(await screen.findByText('Analyze Nutrition'))

    expect(await screen.findByText(/Nutrition Analysis Report/i)).toBeInTheDocument()
    expect(screen.getAllByText('Pizza').length).toBeGreaterThan(0)
    expect(screen.getByText(/How This Was Computed/i)).toBeInTheDocument()

    await waitFor(() => {
      expect(globalThis.fetch).toHaveBeenCalledTimes(1)
    })
  })
})
