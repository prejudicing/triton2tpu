module {
  func.func @main(%X: tensor<1x3x2x5xf32>) -> tensor<1x30xf32> {
    %flat = tensor.collapse_shape %X [[0], [1, 2, 3]] : tensor<1x3x2x5xf32> into tensor<1x30xf32>
    return %flat : tensor<1x30xf32>
  }
}
