// Native dispatch bridge for the local conformance harness. Only compiled
// metallibs enter this process. The Blood kernels own the solver and its math.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

static void check(BOOL ok, id message) {
    if (!ok) {
        fprintf(stderr, "Metal: %s\n", [[message description] UTF8String]);
        exit(1);
    }
}

static NSData *readFile(NSString *path) {
    NSData *data = [NSData dataWithContentsOfFile:path];
    check(data != nil, path);
    return data;
}

int main(void) {
    @autoreleasepool {
        NSError *error = nil;
        NSDictionary *plan = [NSJSONSerialization JSONObjectWithData:readFile(@"dispatch.json")
                                                              options:0 error:&error];
        check(plan != nil, error);
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        check(device && device.hasUnifiedMemory, @"a unified-memory Metal device is required");
        id<MTLCommandQueue> queue = [device newCommandQueue];
        check(queue != nil, @"no command queue");
        NSData *input = readFile(@"upload.bin");
        id<MTLBuffer> data = [device newBufferWithBytes:input.bytes length:input.length
                                               options:MTLResourceStorageModeShared];
        check(data != nil, @"buffer allocation failed");
        NSArray *passes = plan[@"passes"];
        NSUInteger count = [plan[@"count"] unsignedIntegerValue];
        BOOL replay = [plan[@"replay"] boolValue];
        check((replay && count == 3000 && passes.count == 4) ||
              (!replay && count <= 257 && (passes.count == 1 || passes.count == 2)) ||
              (!replay && count <= 65537 && passes.count == 1 && passes[0][@"collective"]), @"unsupported dispatch");
        NSMutableArray<id<MTLComputePipelineState>> *pipelines = [NSMutableArray array];
        for (NSDictionary *pass in passes) {
            NSString *entry = pass[@"entry"];
            NSURL *url = [NSURL fileURLWithPath:[entry stringByAppendingString:@".metallib"]];
            id<MTLLibrary> lib = [device newLibraryWithURL:url error:&error];
            check(lib != nil, error);
            id<MTLFunction> fn = [lib newFunctionWithName:entry];
            check(fn && fn.functionType == MTLFunctionTypeKernel, entry);
            MTLComputePipelineReflection *reflection = nil;
            id<MTLComputePipelineState> pipeline =
                [device newComputePipelineStateWithFunction:fn options:MTLPipelineOptionBindingInfo
                                                 reflection:&reflection error:&error];
            check(pipeline != nil, error);
            check(pipeline.maxTotalThreadsPerThreadgroup >= 64 &&
                  device.maxThreadsPerThreadgroup.width >= 64, @"unsupported threadgroup");
            NSArray *bindings = pass[@"bindings"];
            check(bindings.count == 3 || bindings.count == 4, @"unexpected binding count");
            for (NSDictionary *b in bindings) {
                NSUInteger offset = [b[@"offset"] unsignedIntegerValue];
                NSUInteger length = [b[@"bytes"] unsignedIntegerValue];
                check(offset % 256 == 0 && offset <= data.length && length <= data.length-offset,
                      @"invalid buffer range");
            }
            // An unused size table may be optimized away by the offline compiler.
            NSUInteger shared = [pass[@"collective"][@"shared_bytes"] unsignedIntegerValue];
            check(shared + pipeline.staticThreadgroupMemoryLength <= device.maxThreadgroupMemoryLength,
                  @"unsupported shared tile");
            BOOL hasTile = NO;
            NSUInteger mask = 0;
            for (id<MTLBinding> arg in reflection.bindings) {
                if (arg.type == MTLBindingTypeThreadgroupMemory) {
                    check(!hasTile && arg.index == 0 && shared, @"unexpected threadgroup memory");
                    hasTile = YES;
                    continue;
                }
                if (arg.index == 4 && [pass[@"dynamic"] boolValue]) continue;
                check(arg.type == MTLBindingTypeBuffer && arg.index < bindings.count,
                      @"unexpected pipeline argument");
                NSDictionary *b = bindings[arg.index];
                BOOL write = [b[@"access"] isEqual:@"write"] || [b[@"access"] isEqual:@"atomic"];
                check((arg.access != MTLBindingAccessReadOnly) == write, @"buffer access mismatch");
                mask |= 1u << arg.index;
            }
            check(hasTile == (shared > 0), @"missing threadgroup memory");
            check(mask == (1u << bindings.count)-1, @"missing pipeline argument");
            [pipelines addObject:pipeline];
        }

        NSData *frames = replay ? readFile(@"frames.bin") : nil;
        NSUInteger steps = replay ? 600 : [plan[@"repetitions"] unsignedIntegerValue];
        NSUInteger drive = [plan[@"drive"] unsignedIntegerValue];
        if (replay) {
            check(frames.length == 1 + steps*count*16 && drive >= count*32 &&
                  drive <= data.length && count*16 <= data.length-drive, @"bad motion drive");
        }
        NSMutableData *history = [NSMutableData data];
        NSMutableArray *times = [NSMutableArray array];
        for (NSUInteger step = 0; step < steps; ++step) @autoreleasepool {
            if (replay) memcpy((uint8_t *)data.contents + drive,
                               (const uint8_t *)frames.bytes + 1 + step*count*16, count*16);
            if (!count) continue;
            id<MTLCommandBuffer> command = [queue commandBuffer];
            check(command != nil, @"no command buffer");
            // Separate serial encoders and tracked storage order dependent passes.
            for (NSUInteger i = 0; i < passes.count; ++i) {
                NSDictionary *pass = passes[i];
                id<MTLComputeCommandEncoder> enc = [command computeCommandEncoder];
                check(enc != nil, @"no compute encoder");
                enc.label = pass[@"entry"];
                [enc setComputePipelineState:pipelines[i]];
                uint32_t sizes[4] = {};
                NSUInteger slot = 0;
                for (NSDictionary *b in pass[@"bindings"]) {
                    sizes[slot] = [b[@"bytes"] unsignedIntValue];
                    [enc setBuffer:data offset:[b[@"offset"] unsignedIntegerValue] atIndex:slot++];
                }
                if ([pass[@"dynamic"] boolValue]) {
                    [enc setBytes:sizes length:sizeof sizes atIndex:4];
                }
                NSUInteger shared = [pass[@"collective"][@"shared_bytes"] unsignedIntegerValue];
                if (shared) [enc setThreadgroupMemoryLength:(shared+15)&~(NSUInteger)15 atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake((count+63)/64, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [enc endEncoding];
            }
            [command commit];
            [command waitUntilCompleted];
            check(command.status == MTLCommandBufferStatusCompleted, command.error);
            [times addObject:@((command.GPUEndTime - command.GPUStartTime)*1e6)];
            if (replay) [history appendBytes:data.contents length:count*32];
        }
        if (replay) check([history writeToFile:@"history.bin" atomically:YES], @"history");
        check([[NSData dataWithBytes:data.contents length:data.length] writeToFile:@"readback.bin"
                atomically:YES], @"readback");
        NSDictionary *result = @{@"device":device.name, @"registry_id":@(device.registryID),
                                 @"steps":@(steps), @"command_gpu_us":times};
        NSData *json = [NSJSONSerialization dataWithJSONObject:result options:0 error:&error];
        check([json writeToFile:@"device.json" atomically:YES], @"device report");
    }
    return 0;
}
