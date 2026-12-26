window.MathJax = {
  loader: {
    load: ['[tex]/mathtools', '[tex]/boldsymbol', '[tex]/physics']
  },
  tex: {
    packages: {'[+]': ['mathtools', 'boldsymbol', 'physics']},
    macros: {
      bm: ['\\boldsymbol{#1}', 1]
    }
  },
  output: {
    font: 'mathjax-newcm'
  }
};