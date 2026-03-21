import '@testing-library/jest-dom'

// Mock browser APIs not available in jsdom
global.URL.createObjectURL = () => 'blob:mock-url'
global.URL.revokeObjectURL = () => { }

// Mock navigator.mediaDevices for camera tests
Object.defineProperty(global.navigator, 'mediaDevices', {
    writable: true,
    value: {
        getUserMedia: () =>
            Promise.resolve({
                getTracks: () => [{ stop: () => { }, enabled: true }],
            }),
    },
})
