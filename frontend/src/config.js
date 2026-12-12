// True only in the GitHub Pages build (VITE_STATIC_DEMO=true), where no backend exists.
export const STATIC_DEMO = import.meta.env.VITE_STATIC_DEMO === "true";
