export default {
  multipass: true,
  plugins: [
    'removeDoctype',
    'removeComments',
    'removeMetadata',
    'removeEditorsNSData',
    'cleanupAttrs',
    {
      name: 'convertPathData',
      params: {
        floatPrecision: 2,
      },
    },
    'sortAttrs',
  ],
};
