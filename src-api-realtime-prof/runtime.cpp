#include "runtime.hpp"
#include "scheduler.hpp"
#include <plog/Log.h>
#include <deque>
#include <queue>
#include <mutex>

#include "ipc.h"
#include "dag_parse.hpp"
#include <sys/stat.h>
#include <cstdio>
#include <list>
#include <thread>

#include <random>
#include <algorithm>
#include <sched.h>
#include <pthread.h>
#include <cstdarg>
#include <climits>
#include <cinttypes>

#include <fstream>
#include <iostream>

#if defined(USEPERF)
#include "performance_monitor.hpp"
#include <sys/ioctl.h>
#endif
#include "config_manager.hpp"

// LUT array
int LUT_array[api_types::NUM_API_TYPES] = {-1};
// Initialize ready and poison queues
std::deque<task_nodes *> ready_queue;   // INFO: Use for storing DASH_API tasks only <- APPs will push DASH_API calls into this queue
std::deque<task_nodes *> poison_queue;  // NOTE: enqueue_task will push poison-pills only into this queue
pthread_mutex_t ready_queue_mutex;
pthread_mutex_t poison_queue_mutex;

std::map <pthread_t, cedr_app *> app_thread_map;
pthread_mutex_t app_thread_map_mutex = PTHREAD_MUTEX_INITIALIZER;

void* dash_functions [api_types::NUM_API_TYPES][precision_types::NUM_PRECISION_TYPES][resource_type::NUM_RESOURCE_TYPES] = {NULL};
std::list<std::pair<std::string, void*>> dash_dlhandles = {};

extern "C" void enqueue_kernel(const char* kernel_name, const char* precision_name, uint32_t n_vargs, ...) {
  // Check which type of DASH_API call has been made (if-else)
  // For the selected API call, create list of arguments and push in ready_queue
  // If the poison-pill call has been selected, then push it in poison_queue;

  std::string kernel_str(kernel_name);
  std::string precision_str(precision_name);

  // Special case :0
  // Poison pills are special types of nodes that lack corresponding API calls or API-type enums
  if (kernel_str == "POISON_PILL") {
    LOG_INFO << "I am injecting a poison pill to tell the host thread that I'm done executing";

    task_nodes* new_node = new task_nodes{};
    new_node->task_name = "POISON PILL";
    new_node->parent_app_pthread = pthread_self();
    pthread_mutex_lock(&app_thread_map_mutex);
    new_node->app_pnt = app_thread_map[pthread_self()];
    pthread_mutex_unlock(&app_thread_map_mutex);

    pthread_mutex_lock(&poison_queue_mutex);
    poison_queue.push_back(new_node);
    pthread_mutex_unlock(&poison_queue_mutex);
    LOG_INFO <<"I have pushed the poison pill onto the task list";

    return;
  }

  // Other special case :0
  // The user requested running a kernel that we don't recognize
  if (api_types_map.find(kernel_str) == api_types_map.end()) {
    LOG_WARNING << "Received a request to enqueue a kernel of type \'" << kernel_str << "\', but that kernel isn't recognized by the runtime!";
    return;
  }

  api_types api = api_types_map.at(kernel_str);
  precision_types precision = precision_types_map.at(precision_str);

  va_list args;
  va_start(args, n_vargs);

  LOG_INFO << "I am enqueueing a new \'" << kernel_str << "\' task";

  task_nodes* new_node = new task_nodes{};
  new_node->task_name = kernel_str;
  new_node->task_type = api;
  
  for (int i = 0; i < n_vargs; i++) {
    // The last varg needs to be our completion barrier struct
    if (i == n_vargs - 1) {
      new_node->kernel_barrier = va_arg(args, cedr_barrier_t*);
    } 
    // Otherwise, just push all the void* args into our list
    else {
      new_node->args.push_back(va_arg(args, void*));
    }
  }

  va_end(args);

  for (int resource = 0; resource < resource_type::NUM_RESOURCE_TYPES; resource++) {
    // If we have an implementation for kernel "kernel_str" on resource "resource", ...
    if (dash_functions[api][precision][resource] != nullptr) {
      // Add it to our array of function pointers
      new_node->run_funcs[resource] = (void*) dash_functions[api][precision][resource];
      new_node->supported_resources[resource] = true;
    }
  }

  IF_LOG(plog::debug) {
    LOG_DEBUG << "Supported resources for task \'" << kernel_str << "\' are";
    for (const auto resourceType : new_node->supported_resources){
      LOG_DEBUG << resource_type_names[(uint8_t) resourceType];
    }
  }

  new_node->parent_app_pthread = pthread_self();
  //TODO: Does app_thread_map require a mutex?
  pthread_mutex_lock(&app_thread_map_mutex);
  new_node->app_pnt = app_thread_map[pthread_self()];

 

  new_node->task_id = new_node->app_pnt->task_count;  new_node->app_pnt->task_count++;
  pthread_mutex_unlock(&app_thread_map_mutex);

  // Push this node onto the ready queue
  // Note: this would be a GREAT place for a lock-free multi-producer queue
  // Otherwise, every application trying to push in new work is going to get stuck waiting for some eventual ready queue mutex
  pthread_mutex_lock(&ready_queue_mutex);
  ready_queue.push_back(new_node);
  pthread_mutex_unlock(&ready_queue_mutex);
  LOG_INFO << "I have finished initializing my \'" << kernel_str << "\' node and pushed it onto the task list";
}

void *nk_thread_func(void* app_pnt) {
  cedr_app* app = (cedr_app*) app_pnt;
  pthread_mutex_lock(&app_thread_map_mutex);
#if defined(USEPERF)
  struct perf_event_attr PERF_EA[PERF_EVENT_NUM]; // Might not be needed, can just use single variable
  int FILE_DESCRIPTOR[PERF_EVENT_NUM];
  if (app->perf_enabled) {
    LOG_INFO << "Initializing PERF on " << app->app_name << " with app ID " << app->app_id;
    for (int i=0; i < PERF_EVENT_NUM; i++){
      memset(&(PERF_EA[i]), 0, sizeof(struct perf_event_attr));
      PERF_EA[i].type = PERF_TYPES[perf_event_types[i]];
      PERF_EA[i].size = sizeof(struct perf_event_attr);
      PERF_EA[i].config = perf_events[i];
      PERF_EA[i].disabled = 1;
      PERF_EA[i].exclude_kernel = 1;
      PERF_EA[i].exclude_hv = 1;
      FILE_DESCRIPTOR[i] = perf_event_open(&(PERF_EA[i]), 0, -1, -1, 0);
      if(FILE_DESCRIPTOR[i] == -1){
        const int perf_error = errno;
        LOG_ERROR << "PERF error " << FILE_DESCRIPTOR[i] << " " << strerror(errno) << " on " << perf_events_string[i];
        if (perf_error == EACCES || perf_error == EPERM) {
          fprintf(stderr, "PERF access denied for %s: %s. Check perf_event_paranoid or CAP_PERFMON.\n",
                  perf_events_string[i].c_str(), strerror(perf_error));
          exit(EXIT_FAILURE);
        }
      }
      app->perf_fd[i] = FILE_DESCRIPTOR[i];
      ioctl(app->perf_fd[i], PERF_EVENT_IOC_RESET, 0);
      ioctl(app->perf_fd[i], PERF_EVENT_IOC_ENABLE, 0);
    }
    LOG_INFO << "Reseting perf counters on " << app->app_name << " with app ID " << app->app_id;
  }
#endif
 
  // Cast our voidptr argument to be a function pointer #justCThings
  // int main(int argc, char** argv, char** envp)
  struct timespec real_current_time {};
  clock_gettime(CLOCK_MONOTONIC_RAW, &real_current_time);
  app->start_time = (real_current_time.tv_sec * SEC2NANOSEC + real_current_time.tv_nsec);  
  pthread_mutex_unlock(&app_thread_map_mutex);
  int (*libmain)(int, char**, char**) = (int(*)(int, char**, char**)) app->main_func_handle;  // Call the library's main
  const char* argv = "cedr_app";
  (*libmain)(1, (char**) &argv, nullptr);
  // Once it's complete, enqueue a poison pill to signal the runtime
  enqueue_kernel("POISON_PILL", precision_type_names[0], 0);
  return nullptr;
}

void parseAPIImplementations(ConfigManager &cedr_config) {
  std::list<std::string> dash_so_paths = cedr_config.getDashBinaryPaths();

  for (auto& dash_so_path : dash_so_paths) {
    LOG_INFO << "Attempting to open dash binary at " << dash_so_path;

    void *dash_dlhandle = dlopen(dash_so_path.c_str(), RTLD_LAZY | RTLD_GLOBAL);
  
    if(!dash_dlhandle) {
      fprintf(stderr, "Failed to open DASH library at: %s. Please ensure the shared object is present or adjust your configuration file.\nFurther details are provided below:\n%s\n", dash_so_path.c_str(), dlerror());
      exit(1);
    }

    dash_dlhandles.push_back({dash_so_path, dash_dlhandle});
    LOG_INFO << "Dash binary at " << dash_so_path << " was opened successfully.";
  }

  LOG_INFO << "All dash binaries opened successfully. Scanning for API implementations";
  for (int api = 0; api < api_types::NUM_API_TYPES; api++) {
    for (int precision = 0; precision < precision_types::NUM_PRECISION_TYPES; precision++) {
      for (int resource = 0; resource < resource_type::NUM_RESOURCE_TYPES; resource++) {
        std::string api_name(api_type_names[api]);
        std::string precision_name(precision_type_names[precision]);
        std::string resource_name(resource_type_names[resource]);

        std::string expected_api_function = api_name + "_" + precision_name + "_" + resource_name;
        LOG_DEBUG << "Attempting to find API implementation \'" << expected_api_function << "\'";
        for (auto& handle_pair : dash_dlhandles) {
          std::string dash_so_path = handle_pair.first;
          void* dash_dlhandle = handle_pair.second;
          void* symbol_ptr = dlsym(dash_dlhandle, expected_api_function.c_str());
          if (symbol_ptr == NULL) {
            LOG_DEBUG << "Unable to locate API implementation \'" << expected_api_function << "\'" << " within binary \'" << dash_so_path << "\'";
          } else {
            LOG_INFO << "Located API implementation \'" << expected_api_function << "\'" << "\'" << " within binary \'" << dash_so_path << "\'";
            if (dash_functions[api][precision][resource] != NULL) {
              LOG_WARNING << "We've previously located an implementation of this API, but I'm going to overwrite it now with this newer implementation.";
            } 
            dash_functions[api][precision][resource] = symbol_ptr;
          }
        }
      }
    }
  }
}

void closeAPIImplementations(void) {
  for (auto& handle_pair : dash_dlhandles) {
    dlclose(handle_pair.second);
  }
}

void initializeLUT(ConfigManager &cedr_config) {
  for (int api = 0; api < api_types::NUM_API_TYPES; api++) {
    std::pair<resource_type, uint64_t> min_resource = {resource_type::cpu, std::numeric_limits<uint64_t>::max()};
    for (int res = 0; res < resource_type::NUM_RESOURCE_TYPES; res++) {
      uint64_t exec_time = cedr_config.getDashExecTime((api_types) api, (resource_type) res);
      if (exec_time < min_resource.second) {
        min_resource = { (resource_type) res, exec_time };
      }
    }
    // Simple LUT assignment, assign best resource for current task, might need sophistication to resolve conflict 
    LUT_array[api] = min_resource.first;
  }
}

void writeTimingTrace(FILE* trace_fp, ConfigManager &cedr_config, worker_thread *hardware_thread_handle, bool skipPEs, uint64_t* earliestStart, uint64_t* latestFinish){
  // Log tasks from the completed task queues and free them
  unsigned int total_resource_count = cedr_config.getTotalResources();
  size_t completed_task_queue_length = 0;
  for (unsigned int i = 0; i < total_resource_count; i++) {
    
    pthread_mutex_lock(&(hardware_thread_handle[i].resource_mutex));
    completed_task_queue_length = hardware_thread_handle[i].completed_task_dequeue.size();
    pthread_mutex_unlock(&(hardware_thread_handle[i].resource_mutex));
    
    if(skipPEs){
      if (completed_task_queue_length <= cedr_config.getPeriodicLoggingThreshold()){
        // Wait until PEs completed task queue reaches to the log counter
        continue;
      }
    }
    {
      while (completed_task_queue_length != 0) {
        pthread_mutex_lock(&(hardware_thread_handle[i].resource_mutex));
        task_nodes *task = hardware_thread_handle[i].completed_task_dequeue.front();
        hardware_thread_handle[i].completed_task_dequeue.pop_front();
        pthread_mutex_unlock(&(hardware_thread_handle[i].resource_mutex));

        struct struct_logging log_obj {};
        strcpy(log_obj.app_name, task->app_pnt->app_name);
        log_obj.task_id = task->task_id;
        log_obj.app_id = task->app_pnt->app_id;
        strcpy(log_obj.task_name, task->task_name.c_str());
        strcpy(log_obj.assign_resource_name, task->assigned_resource_name.c_str());
        log_obj.start = task->start;
        log_obj.end = task->end;

        uint64_t s0, e0;  
        s0 = (log_obj.start);
        e0 = (log_obj.end);      

        if (e0 > *latestFinish) {
          *latestFinish = e0;
        }
        if (s0 < *earliestStart) {
          *earliestStart = s0;
        }

        if (trace_fp) {
          fprintf(trace_fp,
          "app_id: %d, app_name: %s, task_id: %d, task_name: %s, "
          "resource_name: %s, ref_start_time: %" PRIu64 ", ref_stop_time: %" PRIu64 ", "
          "actual_exe_time: %" PRIu64 "\n",
          log_obj.app_id, log_obj.app_name, log_obj.task_id, log_obj.task_name, log_obj.assign_resource_name, s0, e0, e0 - s0);
        }
        delete task;

        completed_task_queue_length--;
      }
    }
  }
}

void writeApplicationTrace(FILE* apptrace_fp, ConfigManager &cedr_config,  worker_thread *hardware_thread_handle, std::list<cedr_app *> *completed_nonstreaming_apps, uint64_t* earliestStart, uint64_t* latestFinish, FILE* trace_fp
#if defined(ANOMALY_DETECTION)
	,uint64_t* total_makespan_start
	,uint64_t* total_makespan_end
	,std::list<struct struct_adfeaturelogging> *ad_feature_log
#endif
		){
  // Log completed applications from completed_nonstreaming_app list and free them
  if (apptrace_fp == nullptr){
    LOG_ERROR << "Error outputting schedule trace file!";
  }
  else{
    // Write task logs before freeing the application pointers for recording the task ID and name properly
    writeTimingTrace(trace_fp, cedr_config, hardware_thread_handle, false, earliestStart, latestFinish);
    int logging_threshold = cedr_config.getPeriodicLoggingThreshold();
    int logging_counter = 0;
    for (auto completed_app = completed_nonstreaming_apps->begin(), completed_app_end = completed_nonstreaming_apps->end(); completed_app!=completed_app_end;) {
      struct struct_applogging applog_obj {};
      auto erase_app = (*completed_app);
      completed_app++;
      // A trace cleanup threshold must not discard an application whose final
      // feature sample is still waiting for the next sampling interval.
      if (cedr_config.getPeriodicLogs() && !erase_app->profile_completed_logged) continue;
      strncpy(applog_obj.app_name, erase_app->app_name, 50);
      applog_obj.app_id = erase_app->app_id;
      applog_obj.arrival = erase_app->arrival_time;
      applog_obj.start = erase_app->start_time;
      applog_obj.end = erase_app->finish_time; 
      applog_obj.app_runtime = applog_obj.end - applog_obj.start;
      applog_obj.app_lifetime = applog_obj.end - applog_obj.arrival;
#if defined(ANOMALY_DETECTION)
      *total_makespan_start = applog_obj.start > *total_makespan_start ? *total_makespan_start : applog_obj.start;
      *total_makespan_end = applog_obj.end > *total_makespan_end ? applog_obj.end : *total_makespan_end;
      struct struct_adfeaturelogging featurelog_obj {};
      strncpy(featurelog_obj.app_name, applog_obj.app_name, 50);
      featurelog_obj.app_id = applog_obj.app_id;
      featurelog_obj.arrival = applog_obj.arrival;
      featurelog_obj.start = applog_obj.start;
      featurelog_obj.end = applog_obj.end;
      featurelog_obj.app_runtime = applog_obj.app_runtime;
      featurelog_obj.app_lifetime = applog_obj.app_lifetime;
      featurelog_obj.task_count = erase_app->task_count;
      featurelog_obj.max_in_ready_queue = erase_app->max_in_ready_queue;
      featurelog_obj.max_in_todo_queue = erase_app->max_in_todo_queue;
      featurelog_obj.PE_todo_queue = (unsigned int *)calloc(cedr_config.getTotalResources(), sizeof(unsigned int));
      for (int i = 0; i < cedr_config.getTotalResources(); i++){
        featurelog_obj.PE_todo_queue[i] = erase_app->PE_todo_queue[i];
      }
      featurelog_obj.file_size = erase_app->file_size;
      featurelog_obj.min_task = erase_app->total_task == 0 ? 0 : erase_app->min_task;  //erase_app->min_task; 
      featurelog_obj.max_task =  erase_app->total_task == 0 ? 0 : erase_app->max_task;  //erase_app->max_task;
      featurelog_obj.mean_task = erase_app->total_task == 0 ? 0.0f : (float) erase_app->total_task / (float) erase_app->task_count; //(float) erase_app->total_task / (float) erase_app->task_count;
      #if defined(USEPERF)
      if (cedr_config.getUsePERF()){
        unsigned long long perf_counter[PERF_EVENT_NUM];
        for (int i=0; i < PERF_EVENT_NUM; i++){
          ioctl(erase_app->perf_fd[i], PERF_EVENT_IOC_DISABLE, 0);
        }
        for (int i=0; i < PERF_EVENT_NUM; i++){
          perf_counter[i] = erase_app->perf_fd[i] < 0 ? erase_app->APP_perf_counters[i] : readPerfCounter(erase_app->perf_fd[i]);
          erase_app->APP_perf_counters[i] = perf_counter[i];
          close(erase_app->perf_fd[i]);
          erase_app->perf_fd[i] = -1;
        }
      }
      #endif      
      #if defined(USEPERF)
      if (cedr_config.getUsePERF()){
        for (int i=0; i < PERF_EVENT_NUM; i++){
          featurelog_obj.API_perf_counters[i] = erase_app->API_perf_counters[i];
          featurelog_obj.APP_perf_counters[i] = erase_app->APP_perf_counters[i];
        }
      }
      #endif     
      #if defined(CUPTI_LOGGING)
        for (int i=0; i < CUPTI_EVENT_NUM; i++){
          featurelog_obj.APP_cupti_counters[i] = erase_app->APP_cupti_counters[i];
        }
      #endif
      ad_feature_log->push_back(featurelog_obj);
#endif

      fprintf(apptrace_fp, "app_id: %d, app_name: %s, ref_arrival_time: %" PRIu64 ", ref_start_time: %" PRIu64 ", ref_end_time: %" PRIu64 ", app_runtime: %" PRIu64 ", app_lifetime: %" PRIu64 " \n",
              applog_obj.app_id, applog_obj.app_name, applog_obj.arrival, applog_obj.start, applog_obj.end, applog_obj.app_runtime, applog_obj.app_lifetime);

      completed_nonstreaming_apps->remove(erase_app);
      free(erase_app->PE_todo_queue);
      free(erase_app);
      // Exit if logging threshold is reached
      logging_counter++;
      if(logging_counter == logging_threshold){
	      break;
      }
    }
  }
}
#define n_samples 100

void launchDaemonRuntime(ConfigManager &cedr_config, pthread_t *resource_handle, worker_thread *hardware_thread_handle) {
  LOG_DEBUG << "Beginning execution of Performance mode";
 // float input_data[42*n_samples];
//  float output_data[42*n_samples];
 // std::fill_n(input_data, 42*n_samples, 10.0f);
 // std::fill_n(output_data, 42*n_samples, 50.0f);
 // const char* command = "./zcu102_power_test.elf -d -n 50 -t 1";
//  struct timespec start_ae, end_ae;
//  unsigned long long total_latency = 0; // Total latency over all iterations
  // Repeat the operation for 1000 times
  //std::cout << "power results before the model is running" << std::endl;
  //std::future<int> result = std::async(std::launch::async, std::system, command);
    
  //result.get(); // Wait for the asynchronous task to complete  // Wait for the user to press Enter to continue
  //std::cout << "power results while the model is running" << std::endl;
  //result = std::async(std::launch::async, std::system, command);
  //for (int i = 0; i < 1000; i++)
  //autoencoder_kernel(input_data, output_data, n_samples);
  //result.get();
  //std::cout << "power analysis is done" << std::endl;
  
  //exit(0); // or return 0; if it's within the main function

  /*for (int i = 0; i < 10; ++i) {
      clock_gettime(CLOCK_MONOTONIC_RAW, &start_ae);
      autoencoder_kernel(input_data, output_data, n_samples);
      clock_gettime(CLOCK_MONOTONIC_RAW, &end_ae);

      unsigned long long latency_ns = 
          (end_ae.tv_sec - start_ae.tv_sec) * 1000000000 +
          (end_ae.tv_nsec - start_ae.tv_nsec);
      
      total_latency += latency_ns;
  }  
  
  float average_latency_us = static_cast<float>(total_latency / n_samples) / 10000.0f;

  std::cout << "Average Hardware Autoencoder latency per sample: " << average_latency_us << " microseconds" << std::endl;
 
  
  exit(0); // or return 0; if it's within the main function
  */

  struct timespec real_current_time {};

  struct timespec sleep_time {};
  sleep_time.tv_sec = 0;
  sleep_time.tv_nsec = 2000;
  std::list<struct struct_logging> stream_timing_log;

  // Schedule timing
  struct timespec schedule_starttime {};
  struct timespec schedule_stoptime {};
  std::list<struct struct_schedlogging> sched_log;
  std::list<struct struct_applogging> app_log;
#if defined(ANOMALY_DETECTION)
  std::list<struct struct_adfeaturelogging> ad_feature_log;
  uint64_t total_makespan_start=0xFFFFFFFFFFFFFFFF;
  uint64_t total_makespan_end=0;
#endif
  unsigned int current_ready_queue_size = 0;
  uint64_t clock_vir0, clock_vir1;

  struct timespec ipc_time_start {}; 
  struct timespec ipc_time_end{};

  LOG_INFO << "Initializing the shared memory region in the server to communicate with the clients";
  struct process_ipc_struct ipc_cmd {};
  ipc_cmd.message = (ipc_message_struct *) calloc(1, sizeof(ipc_message_struct));
  initialize_sh_mem_server(&ipc_cmd);

  // Scan our provided API binary for implementations that can be used for each of our various APIs
  parseAPIImplementations(cedr_config);
  initializeLUT(cedr_config);

  // Construct a min heap-style priority queue where the application with the
  // lowest arrival time is always on top
  auto app_comparator = [](cedr_app *first, cedr_app *second) { return second->arrival_time < first->arrival_time; };
  std::priority_queue<cedr_app *, std::vector<cedr_app *>, decltype(app_comparator)> unarrived_apps(app_comparator);

  std::list<cedr_app *> arrived_nonstreaming_apps;
  std::list<cedr_app *> completed_nonstreaming_apps;

  int appNum = 0;

  size_t completed_task_queue_length = 0;

  uint32_t free_resource_count = cedr_config.getTotalResources();

  pthread_mutex_init(&ready_queue_mutex, NULL);
  pthread_mutex_init(&poison_queue_mutex, NULL);

  std::map<std::string, void *> sharedObjectMap;    // NOTE: May not be needed
  std::map<std::string, cedr_app *> applicationMap;

  // Initialize exponential distribution and random number generator
  std::default_random_engine generator(cedr_config.getRandomSeed());
  std::exponential_distribution<double> distribution(1.0f);

  // Create directory for the daemon process to capture the execution time for the submitted jobs
  struct stat info {};
  std::string log_path;
  FILE *trace_fp = nullptr;
  FILE *schedtrace_fp = nullptr;
  FILE *apptrace_fp = nullptr;
#if defined(ANOMALY_DETECTION)
  uint64_t ad_features_log_id = 0;
#endif
  if (stat("./log_dir/", &info) != 0) {
    mkdir("./log_dir/", S_IRWXU | S_IRWXG | S_IROTH | S_IXOTH);
    chmod("./log_dir/", S_IRWXU | S_IRWXG | S_IROTH | S_IXOTH);
  }
  {
    int run_id = 0;
    std::string run_folder_name = "./log_dir/experiment";
    while (true) {
      if (stat((run_folder_name + std::to_string(run_id)).c_str(), &info) != 0) {
        mkdir((run_folder_name + std::to_string(run_id)).c_str(), S_IRWXU | S_IRWXG | S_IROTH | S_IXOTH);
        chmod((run_folder_name + std::to_string(run_id)).c_str(), S_IRWXU | S_IRWXG | S_IROTH | S_IXOTH);
        log_path = run_folder_name + std::to_string(run_id);
        break;
      }
      run_id++;
    }
  
    if(cedr_config.getLogTraces() && cedr_config.getPeriodicLogs()){
      #if defined(TASK_LOGGING)
      trace_fp = fopen((log_path + "/timing_trace.log").c_str(), "a");
      schedtrace_fp = fopen((log_path + "/schedule_trace.log").c_str(), "a");
      #endif 
      apptrace_fp = fopen((log_path + "/appruntime_trace.log").c_str(), "a");
    }
#if defined(ANOMALY_DETECTION)
    //if(cedr_config.getPeriodicLogs()){
    //  ad_features_fp = fopen((log_path + "/ad_features.csv").c_str(), "a");
    //  if(ad_features_fp == nullptr){
    //    LOG_ERROR << "Error outputting anomaly detection feature file!";
    //  }
    //  fprintf(ad_features_fp, "app_id,app_name,app_size,app_runtime,app_task_count,max_in_ready_queue,max_in_todo_queue,ref_arrival_time,app_diff_arrival_time,app_lifetime,app_api_min,app_api_max,app_api_mean,app_is_running");
    //  for (int i = 0; i < cedr_config.getTotalResources(); i++) {
    //   fprintf(ad_features_fp, ",%s_todo_queue", hardware_thread_handle[i].resource_name.c_str());
    //  }
    //  for (int i = 0; i < cedr_config.getTotalResources(); i++) {
    //   fprintf(ad_features_fp, ",%s", hardware_thread_handle[i].resource_name.c_str());
    //  }
    //  fprintf(ad_features_fp, "\n");
    //}
#endif
    LOG_INFO << "Run logs will be created in : " << log_path;
  }


  uint64_t emul_time;
  uint64_t prev_emul_time;
  bool receivedFirstSubDag = false;
  // Bind all the parameters to this lambda from their outside references such that, when we call the lambda, we don't
  // need a million arguments
  auto shouldExitEarly = [&cedr_config, &receivedFirstSubDag, &unarrived_apps, &arrived_nonstreaming_apps]() {
    return (cedr_config.getExitWhenIdle() && receivedFirstSubDag && unarrived_apps.empty() && arrived_nonstreaming_apps.empty());
  };

  // Build a CPU set that will allow us to assign all NK threads to run on cores other than where CEDR is
  cpu_set_t non_kernel_cpuset;
  const unsigned int processor_count = std::thread::hardware_concurrency();
  CPU_ZERO(&non_kernel_cpuset);
  for (int cpu_id = 1; cpu_id < processor_count; cpu_id++) {
    CPU_SET(cpu_id, &non_kernel_cpuset);
  }

  // Variable to keep track of killed/resolved applications
  int resolved_app_count = 0; 
  int killed_app_count = 0;

  // Periodic logging information
  uint64_t total_sched_overhead = 0;
  unsigned int total_ready_tasks = 0;

  uint64_t earliestStart = std::numeric_limits<uint64_t>::max();
  uint64_t latestFinish = 0;
  prev_emul_time = cedrGetTime(hardware_thread_handle[0].time_per_cycle);

#if defined(ANOMALY_DETECTION)
  auto sampleProfiles = [&](bool force) {
    if (!cedr_config.getLogTraces() || !cedr_config.getPeriodicLogs()) return;
    const uint64_t now = cedrGetTime(hardware_thread_handle[0].time_per_cycle);
    if (!force && now - prev_emul_time < cedr_config.getLoggingPeriod()) return;
    prev_emul_time = now;
    const bool pending = std::any_of(completed_nonstreaming_apps.begin(), completed_nonstreaming_apps.end(),
                                     [](cedr_app *app) { return !app->profile_completed_logged; });
    if (arrived_nonstreaming_apps.empty() && !pending) return;
    FILE *fp = fopen((log_path + "/ad_features.csv").c_str(),
                     cedr_config.getOverwritePeriodicLog() ? "w" : "a");
    if (!fp) { perror("ad_features.csv"); exit(EXIT_FAILURE); }
    if (ad_features_log_id++ == 0 || cedr_config.getOverwritePeriodicLog()) {
      fprintf(fp, "app_id,app_name,app_size,app_runtime,app_task_count,max_in_ready_queue,max_in_todo_queue,ref_arrival_time,app_diff_arrival_time,app_lifetime,app_api_min,app_api_max,app_api_mean");
      for (unsigned i = 0; i < cedr_config.getTotalResources(); ++i)
        fprintf(fp, ",%s_todo_queue", hardware_thread_handle[i].resource_name.c_str());
      for (unsigned i = 0; i < cedr_config.getTotalResources(); ++i)
        fprintf(fp, ",%s", hardware_thread_handle[i].resource_name.c_str());
#if defined(USEPERF)
      if (cedr_config.getUsePERF()) {
        for (const auto &name : perf_events_string) fprintf(fp, ",API_%s", name.c_str());
        for (const auto &name : perf_events_string) fprintf(fp, ",APP_%s", name.c_str());
      }
#endif
#if defined(CUPTI_LOGGING)
      for (const auto &name : eventNames) fprintf(fp, ",APP_cupti_%s", name);
#endif
      fprintf(fp, ",app_is_running\n");
    }
    uint64_t previous_arrival = 0;
    bool first_sample = true;
    auto writeSample = [&](cedr_app *app, bool running) {
      pthread_mutex_lock(&app_thread_map_mutex);
      if (!app->start_time || (!running && app->profile_completed_logged)) {
        pthread_mutex_unlock(&app_thread_map_mutex);
        return;
      }
      total_makespan_start = std::min(total_makespan_start, app->start_time);
      const uint64_t observation_time = cedrGetTime(hardware_thread_handle[0].time_per_cycle);
      const uint64_t span = observation_time > total_makespan_start ? observation_time - total_makespan_start : 0;
      const uint64_t end = running ? observation_time : app->finish_time;
      const uint64_t elapsed = end > app->start_time ? end - app->start_time : 0;
      const uint64_t arrival_diff = first_sample ? 0 :
          (app->arrival_time > previous_arrival ? app->arrival_time - previous_arrival : previous_arrival - app->arrival_time);
      previous_arrival = app->arrival_time;
      first_sample = false;
      fprintf(fp, "%d,%s,%llu,%" PRIu64 ",%d,%u,%u,%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%f",
              app->app_id, app->app_name, app->file_size, elapsed, app->task_count,
              app->max_in_ready_queue, app->max_in_todo_queue, app->arrival_time, arrival_diff,
              end > app->arrival_time ? end - app->arrival_time : 0,
              app->total_task ? app->min_task : 0, app->max_task,
              app->task_count ? double(app->total_task) / app->task_count : 0.0);
      for (unsigned i = 0; i < cedr_config.getTotalResources(); ++i) fprintf(fp, ",%u", app->PE_todo_queue[i]);
      for (unsigned i = 0; i < cedr_config.getTotalResources(); ++i)
        fprintf(fp, ",%f", span ? double(hardware_thread_handle[i].total_runtime) / span : 0.0);
#if defined(USEPERF)
      if (cedr_config.getUsePERF()) {
        for (int i = 0; i < PERF_EVENT_NUM; ++i) fprintf(fp, ",%llu", app->API_perf_counters[i]);
        for (int i = 0; i < PERF_EVENT_NUM; ++i) {
          if (app->perf_fd[i] >= 0) {
            if (!running) ioctl(app->perf_fd[i], PERF_EVENT_IOC_DISABLE, 0);
            app->APP_perf_counters[i] = readPerfCounter(app->perf_fd[i]);
            if (!running) { close(app->perf_fd[i]); app->perf_fd[i] = -1; }
          }
          fprintf(fp, ",%llu", app->APP_perf_counters[i]);
        }
      }
#endif
#if defined(CUPTI_LOGGING)
      for (int i = 0; i < CUPTI_EVENT_NUM; ++i) fprintf(fp, ",%llu", app->APP_cupti_counters[i]);
#endif
      fprintf(fp, ",%d\n", running ? 1 : 0);
      if (!running) app->profile_completed_logged = true;
      pthread_mutex_unlock(&app_thread_map_mutex);
    };
    for (auto app : arrived_nonstreaming_apps) writeSample(app, true);
    for (auto app : completed_nonstreaming_apps) writeSample(app, false);
    fclose(fp);
  };
#endif

  // Begin execution
  LOG_INFO << "Indefinite run starting";
  while (true) {
    sh_mem_server_process_cmd(&ipc_cmd);
    if (ipc_cmd.cmd_type == SH_OBJ) { // Command for new application received
      // clock_gettime(CLOCK_MONOTONIC_RAW, &ipc_time_start);
      char soPaths[IPC_MAX_APPS][IPC_MAX_PATH_LEN];
      uint64_t num_instances[IPC_MAX_APPS];
      uint64_t periods[IPC_MAX_APPS];
      memcpy(soPaths, ipc_cmd.message->path_to_so, sizeof(soPaths));
      memcpy(num_instances, ipc_cmd.message->num_instances, sizeof(num_instances));
      memcpy(periods, ipc_cmd.message->periodicity, sizeof(periods));

      receivedFirstSubDag = true;

      for (auto appIdx = 0; appIdx < IPC_MAX_APPS; appIdx++) {
        LOG_VERBOSE << "Processing Application slot number " << appIdx << " from the IPC cmd";
        if (strlen(soPaths[appIdx]) == 0) {
          LOG_VERBOSE << "This slot was empty, assuming we're done injecting DAGs";
          break;
        }
        const std::string pathToSO(soPaths[appIdx]);
        const uint64_t num_inst = num_instances[appIdx];
        const uint64_t period = uint64_t(periods[appIdx]);       
        if (num_inst == 0) {
          LOG_WARNING << "APP " << pathToSO << " was injected, but 0 instances were requested, so I'm skipping it";
          continue;
        }

        std::string appName;
        // If we don't have any '/' in the string, assume the DAG name is the full path name
        if (pathToSO.find('/') == std::string::npos) {
          appName = pathToSO;
        } else {
          appName = pathToSO.substr(pathToSO.find_last_of('/') + 1);
        }
        LOG_INFO << "Received application: " << appName << ". Will attempt to inject " << num_inst << " instances of it with a period of " << period << " microseconds";
        cedr_app *prototypeAppPtr;
        auto appIsPresent = applicationMap.find(appName);
        if (appIsPresent == applicationMap.end()) {
          LOG_DEBUG << appName << " is not cached. Parsing and caching";
          prototypeAppPtr = parse_binary(pathToSO, sharedObjectMap);
          if (prototypeAppPtr != nullptr) {
            applicationMap[appName] = prototypeAppPtr;
          }
          else {
            LOG_ERROR << "Failed to open application shared object due to previous errors! Ignoring application " << appName;
          }
        } else {
          LOG_DEBUG << appName << " was cached, initializing with existing prototype";
          prototypeAppPtr = appIsPresent->second;
        }

        uint64_t new_apps_instantiated = 0;
        cedr_app *new_app;
        uint64_t accum_period = period;
        if (period > 0) {
          distribution = std::exponential_distribution<double>(1.0f / period);
        }

      #if defined(ANOMALY_DETECTION)
        struct stat st;
        stat(pathToSO.c_str(), &st);
      #endif
      while (prototypeAppPtr && (new_apps_instantiated < num_inst)) {
        emul_time = cedrGetTime(hardware_thread_handle[0].time_per_cycle);
        new_app = (cedr_app *)calloc(1, sizeof(cedr_app));
        *new_app = *prototypeAppPtr;
        new_app->app_id = appNum;
        new_app->task_count = 0;
        new_app->is_running = false;
        new_app->start_time = 0;
        new_app->profile_completed_logged = false;
#if defined(USEPERF)
        new_app->perf_enabled = cedr_config.getUsePERF();
        std::fill_n(new_app->perf_fd, PERF_EVENT_NUM, -1);
#endif
        new_app->arrival_time = emul_time + accum_period * US2NANOSEC;
        #if defined(ANOMALY_DETECTION)
          new_app->file_size = st.st_size;
          new_app->max_in_ready_queue = 0;
          new_app->max_in_todo_queue = 0;
          new_app->PE_todo_queue = (unsigned int *)calloc(cedr_config.getTotalResources(), sizeof(unsigned int));
          for (int i = 0; i < cedr_config.getTotalResources(); i++){// Newly added in order not to get incorrect and large todo_queue values.
            new_app->PE_todo_queue[i] = 0;
          }
          new_app->min_task = 0xFFFFFFFFFFFFFFFF;
          new_app->max_task = 0;
          new_app->total_task = 0;
          new_app->anomaly_or_not = false;
          #if defined(USEPERF)
          if (cedr_config.getUsePERF()){
            for (int i=0; i < PERF_EVENT_NUM; i++){
              new_app->API_perf_counters[i] = 0;
              new_app->APP_perf_counters[i] = 0;
            }
          }
          #endif          
          #if defined(CUPTI_LOGGING)
            for (int i=0; i < CUPTI_EVENT_NUM; i++){
              new_app->APP_cupti_counters[i] = 0;
            }
          #endif
          #endif
          if (cedr_config.getFixedPeriodicInjection()) {
            accum_period += period;
          } else {
            accum_period += distribution(generator);
          }
          appNum++;
          unarrived_apps.push(new_app);
          new_apps_instantiated++;
        }
      }

      ipc_cmd.cmd_type = NOPE;
      // clock_gettime(CLOCK_MONOTONIC_RAW, &ipc_time_end);
      // LOG_WARNING << "Injecting new applications took " << (ipc_time_end.tv_sec - ipc_time_start.tv_sec) *
      // SEC2NANOSEC + (ipc_time_end.tv_nsec - ipc_time_start.tv_nsec) << " nanoseconds";

    } else if (ipc_cmd.cmd_type == SERVER_EXIT || shouldExitEarly()) {
        LOG_INFO << "Command to terminate daemon process received";
        // Wait for HW threads termination
        for (int i = 0; i < cedr_config.getTotalResources(); i++) {
          while (true){
            pthread_mutex_lock(&(hardware_thread_handle[i].resource_mutex));
            if (hardware_thread_handle[i].resource_state == 0) {
              hardware_thread_handle[i].resource_state = 3;
              pthread_mutex_unlock(&(hardware_thread_handle[i].resource_mutex));
              break;
            }
            pthread_mutex_unlock(&(hardware_thread_handle[i].resource_mutex));
          }
        }

      if (arrived_nonstreaming_apps.size() != 0) {
      	LOG_INFO << "Remaining applications running are " << arrived_nonstreaming_apps.size();
      }
      // Join the app threads that have completed
      pthread_mutex_lock(&poison_queue_mutex);
      for (auto task : poison_queue){
        pthread_join(task->parent_app_pthread, NULL);
        // TODO: Mark end time as the push time of poison task instead of current_time.
        task->app_pnt->finish_time = cedrGetTime(hardware_thread_handle[0].time_per_cycle);
        printf("Entering poison_queue for loop!!!\n");
        #if defined(USEPERF)
        if (cedr_config.getUsePERF()){
          unsigned long long perf_counter[PERF_EVENT_NUM];
          for (int i=0; i < PERF_EVENT_NUM; i++){
            ioctl(task->app_pnt->perf_fd[i], PERF_EVENT_IOC_DISABLE, 0);
          }
          for (int i=0; i < PERF_EVENT_NUM; i++){
            perf_counter[i] = readPerfCounter(task->app_pnt->perf_fd[i]);
            task->app_pnt->APP_perf_counters[i] = perf_counter[i];
            close(task->app_pnt->perf_fd[i]);
            task->app_pnt->perf_fd[i] = -1;
          }
        }
        #endif
        resolved_app_count++;
        arrived_nonstreaming_apps.remove(task->app_pnt);
        
        // Removing corresponding pthread map of erased_app
        pthread_mutex_lock(&app_thread_map_mutex);
        auto map_remove = app_thread_map.find(task->app_pnt->app_pthread);
        app_thread_map.erase(map_remove);   
        pthread_mutex_unlock(&app_thread_map_mutex);
        
	if(cedr_config.getLogTraces()){
          completed_nonstreaming_apps.push_front(task->app_pnt);
	}
        LOG_INFO << "Joined pthread of application " << task->app_pnt->app_name << "_" << task->app_pnt->app_id;
      }
      pthread_mutex_unlock(&poison_queue_mutex);

      // Kick out forcibly the arrived_nonstreaming_apps threads that are still running
      // INFO: These applications are not logged
      if (arrived_nonstreaming_apps.size() != 0){
        LOG_INFO << "At the end, remaining unresolved app number is " << arrived_nonstreaming_apps.size();
        while (arrived_nonstreaming_apps.size() != 0){
          std::list<cedr_app *>::iterator it;
          it = arrived_nonstreaming_apps.begin();
          auto running_app = *it;
          pthread_cancel(running_app->app_pthread);
	        pthread_join(running_app->app_pthread, NULL);
#if defined(ANOMALY_DETECTION)
          emul_time = cedrGetTime(hardware_thread_handle[0].time_per_cycle); 
	        running_app->finish_time = emul_time;
          total_makespan_start = running_app->start_time > total_makespan_start ? total_makespan_start : running_app->start_time;
          total_makespan_end = running_app->finish_time > total_makespan_end ? running_app->finish_time : total_makespan_end;
          struct struct_adfeaturelogging featurelog_obj {};
          strncpy(featurelog_obj.app_name, running_app->app_name, 50);
          featurelog_obj.app_id = running_app->app_id;
          featurelog_obj.arrival = running_app->arrival_time;
          featurelog_obj.start = running_app->start_time;
          featurelog_obj.end = running_app->finish_time;
          featurelog_obj.app_runtime = running_app->finish_time - running_app->start_time;
          featurelog_obj.app_lifetime = running_app->finish_time - running_app->arrival_time;
          featurelog_obj.task_count = running_app->task_count;
          featurelog_obj.max_in_ready_queue = running_app->max_in_ready_queue;
          featurelog_obj.max_in_todo_queue = running_app->max_in_todo_queue;
          featurelog_obj.PE_todo_queue = (unsigned int *)calloc(cedr_config.getTotalResources(), sizeof(unsigned int));
          for (int i = 0; i < cedr_config.getTotalResources(); i++){
            featurelog_obj.PE_todo_queue[i] = running_app->PE_todo_queue[i];
          }
          featurelog_obj.file_size = running_app->file_size;
          //featurelog_obj.min_task = running_app->min_task;
          
          featurelog_obj.min_task = running_app->total_task == 0 ? 0 : running_app->min_task;     
          featurelog_obj.max_task = running_app->total_task == 0 ? 0 : running_app->max_task;
          //printf("running_app->total_task = %d\n",running_app->total_task);
          //printf("running_app->total_task = %d\n",featurelog_obj.min_task);
          //featurelog_obj.mean_task = (float) running_app->total_task / (float) running_app->task_count;
          featurelog_obj.mean_task = running_app->total_task == 0 ? 0.0f : (float) running_app->total_task / (float) running_app->task_count;

          #if defined(USEPERF)
          if (cedr_config.getUsePERF()){
            for (int i=0; i < PERF_EVENT_NUM; i++){
              featurelog_obj.API_perf_counters[i] = running_app->API_perf_counters[i];
              featurelog_obj.APP_perf_counters[i] = running_app->APP_perf_counters[i];
              printf("API_perf_counters[%d] = %llu\n", i, (unsigned long long)featurelog_obj.API_perf_counters[i]);
              printf("APP_perf_counters[%d] = %llu\n", i, (unsigned long long)featurelog_obj.APP_perf_counters[i]);

            }
          }
          #endif          
          #if defined(CUPTI_LOGGING)
            for (int i=0; i < CUPTI_EVENT_NUM; i++){
              featurelog_obj.APP_cupti_counters[i] = running_app->APP_cupti_counters[i];
            }
          #endif
          ad_feature_log.push_back(featurelog_obj);
#endif
          killed_app_count++;
          pthread_mutex_lock(&app_thread_map_mutex);
          app_thread_map.erase(running_app->app_pthread);
          pthread_mutex_unlock(&app_thread_map_mutex);
          arrived_nonstreaming_apps.remove(running_app);
        }
      }

      ipc_cmd.cmd_type = NOPE;
      LOG_INFO << "Exit command initiated. Terminating runtime while-loop";
#if defined(ANOMALY_DETECTION)
      sampleProfiles(true);
#endif
      break;
    }

    // Push the heads nodes of the the newly arrived applications on the ready_queue  
    emul_time = cedrGetTime(hardware_thread_handle[0].time_per_cycle); 
   
    while (!unarrived_apps.empty() && (unarrived_apps.top()->arrival_time <= emul_time)) {
      cedr_app *app_inst = unarrived_apps.top();
      LOG_DEBUG << "Application: (" << app_inst->app_name << ", " << app_inst->app_id << ") arrived at time " << emul_time;
      unarrived_apps.pop();

      app_inst->arrival_time = emul_time;
      // numParallelApps++;
      arrived_nonstreaming_apps.push_back(app_inst);
      //LOG_INFO << "Unarrived apps size: " << unarrived_apps.size();
      //LOG_INFO << "Arrived Non-streaming app queue size " << arrived_nonstreaming_apps.size();
    }

    for (auto app : arrived_nonstreaming_apps){
      // TODO: Pass proper data type to pthread_create as function handle
      if (!app->is_running) {
        LOG_INFO << "[DEBUG_SETAFFINITY] Trying to set the first pthread affinity";
        pthread_attr_t non_kernel_attr;
        pthread_attr_init(&non_kernel_attr);
        //int affinity_check = pthread_attr_setaffinity_np(&non_kernel_attr, sizeof(cpu_set_t) * (cedr_config.getResourceArray()[resource_type::cpu] - 1),
        //                                                   &non_kernel_cpuset);
        int affinity_check = pthread_attr_setaffinity_np(&non_kernel_attr, sizeof(cpu_set_t),
                                                           &non_kernel_cpuset);
        //int affinity_check = pthread_attr_setaffinity_np(&non_kernel_attr, non_kernel_cpusize, non_kernel_cpuset);
        if (affinity_check != 0){
          LOG_ERROR << "Failed to set cpu affinity for nk thread. Returned value from pthread_setaffinity_np is " << affinity_check;
          exit(1);
        }
        pthread_attr_setinheritsched(&non_kernel_attr, PTHREAD_EXPLICIT_SCHED);
        int setschedpolicy_check = pthread_attr_setschedpolicy(&non_kernel_attr, SCHED_OTHER);
        if (setschedpolicy_check != 0){
          LOG_ERROR << "Failed to set scheduling policy for application " << app->app_name << " with app_id " << app->app_id;
        }
        sched_param non_kernel_schedparams;
        non_kernel_schedparams.sched_priority = 0;
        pthread_attr_setschedparam(&non_kernel_attr, &non_kernel_schedparams);

        // NOTE: Finally creating thread
        uint64_t clock_vir = cedrGetTime(hardware_thread_handle[0].time_per_cycle);          
        pthread_mutex_lock(&app_thread_map_mutex);
        int create_result = pthread_create(&(app->app_pthread), &non_kernel_attr, nk_thread_func, (void*) app); //app->main_func_handle
        pthread_attr_destroy(&non_kernel_attr);
        if (create_result != 0) {
          fprintf(stderr, "Application thread creation failed: %s\n", strerror(create_result));
          exit(EXIT_FAILURE);
        }
        //app->start_time = clock_vir;
        app->is_running = true;
        LOG_INFO << "Thread for application " << app->app_name << " launched!";
        app_thread_map[app->app_pthread] = app; // NEW: Store application structs indexed by their main thread
        pthread_mutex_unlock(&app_thread_map_mutex);
      }
    }

    pthread_mutex_lock(&ready_queue_mutex);     // TODO: Optimize so that ready_queue doesn't remain locked for the entire performScheduling routine
    if (!ready_queue.empty()) {
      LOG_INFO << "Scheduling round found " << ready_queue.size() << " tasks in ready task queue!";
      current_ready_queue_size = ready_queue.size();
      clock_vir0 = cedrGetTime(hardware_thread_handle[0].time_per_cycle);
      performScheduling(cedr_config, ready_queue, hardware_thread_handle, free_resource_count);
      clock_vir1 = cedrGetTime(hardware_thread_handle[0].time_per_cycle);
    }
    pthread_mutex_unlock(&ready_queue_mutex);
    if(current_ready_queue_size!=0 && cedr_config.getLogTraces()){
      struct struct_schedlogging schedlog_obj {};
      schedlog_obj.ready_queue_size = current_ready_queue_size;
      schedlog_obj.start = clock_vir0;
      schedlog_obj.end = clock_vir1;
      schedlog_obj.scheduling_overhead = (clock_vir1 - clock_vir0);
      LOG_INFO << "scheduling_overhead: " << (clock_vir1 - clock_vir0);

      LOG_DEBUG << "Ready queue has " << ready_queue.size() << " number of tasks after launching application threads!";
      sched_log.push_back(schedlog_obj);
      if(cedr_config.getPeriodicLogs()){
        if(sched_log.size() == cedr_config.getPeriodicLoggingThreshold()){
          {
            std::list<struct struct_schedlogging>::iterator it;
            it = sched_log.begin();

            if (schedtrace_fp == nullptr){
              LOG_ERROR << "Error outputting schedule trace file!";
            }
            else{
              while (it != sched_log.end()){
                struct struct_schedlogging schedlog_element = *it;
                uint64_t s1 = schedlog_element.start;
                uint64_t e1 = schedlog_element.end;

                fprintf(schedtrace_fp, "ready_queue_size: %u, ref_start_time: %" PRIu64 ", ref_stop_time: %" PRIu64 ", sheduling_overhead: %" PRIu64 " ns\n",
                        schedlog_element.ready_queue_size, s1, e1, e1-s1);
                total_sched_overhead += (e1-s1);
                total_ready_tasks += schedlog_element.ready_queue_size;
                it = sched_log.erase(it);
              }
            }
          }
        } // Log counter reached
      } // Periodic logging enabled
      current_ready_queue_size = 0;
    } // Logging enabled

    // Drain completed tasks before sampling/cleaning up their parent applications.
    if(cedr_config.getLogTraces()){
      if(cedr_config.getPeriodicLogs()){
        writeTimingTrace(trace_fp, cedr_config, hardware_thread_handle, true, &earliestStart, &latestFinish);
      } // Periodic logging enabled
    } // Logging enabled
    

    // Remove completed applications from arrived_nonstreaming_apps queue and 
    // push to the completed_nonstreaming_apps queue for logging purposes
    pthread_mutex_lock(&poison_queue_mutex);
    for (auto poison_task = poison_queue.begin(), poison_task_end = poison_queue.end(); poison_task != poison_task_end;){
      auto poison_task_erase = poison_task; poison_task++;
      const auto erased_app = (*poison_task_erase)->app_pnt;

      int J = pthread_join((*poison_task_erase)->parent_app_pthread, NULL);
      erased_app->finish_time = cedrGetTime(hardware_thread_handle[0].time_per_cycle);
      
      if (J==0) {
        LOG_VERBOSE << "Joined application (non-kernel) thread with id " << erased_app->app_pthread;
        resolved_app_count++;
        LOG_INFO << "Number of resolved applications: " << resolved_app_count << "; Number of killed applications: " << killed_app_count;
      } else {
        // TODO: Instead of killing CEDR, can we use pthread_cancel to force quit? 
	      // In that case CEDR won't need to exit.
        LOG_ERROR << "Failed to join thread with id " << erased_app->app_pthread;
        exit(1);
      }
      arrived_nonstreaming_apps.remove(erased_app);
      // Removing corresponding pthread map of erased_app
      pthread_mutex_lock(&app_thread_map_mutex);
      auto map_remove = app_thread_map.find(erased_app->app_pthread);
      app_thread_map.erase(map_remove);
      pthread_mutex_unlock(&app_thread_map_mutex);

      if(cedr_config.getLogTraces()){
        completed_nonstreaming_apps.push_front(erased_app);

      }
      delete *poison_task_erase;
      poison_queue.erase(poison_task_erase);
    }
    pthread_mutex_unlock(&poison_queue_mutex);
#if defined(ANOMALY_DETECTION)
    sampleProfiles(arrived_nonstreaming_apps.empty() && !completed_nonstreaming_apps.empty());
    if (!completed_nonstreaming_apps.empty() && completed_nonstreaming_apps.back()->profile_completed_logged) {
      writeApplicationTrace(apptrace_fp, cedr_config, hardware_thread_handle, &completed_nonstreaming_apps,
                            &earliestStart, &latestFinish, trace_fp, &total_makespan_start, &total_makespan_end, &ad_feature_log);
      for (auto &feature : ad_feature_log) free(feature.PE_todo_queue);
      ad_feature_log.clear();
    }
#endif
    // pthread_yield();
    #if defined(ANOMALY_DETECTION)

    std::vector<int>anomaly_app_ids;
    std::string line;
    int id;
    std::ifstream file_handler("anomaly_ids.txt");
    if (file_handler.is_open()) {
      while (file_handler>>id) {
      anomaly_app_ids.push_back(id);
      }
      file_handler.close();
    }

    if (arrived_nonstreaming_apps.size() != 0){
      for (auto anomaly_id : anomaly_app_ids){
        for (auto running_app : arrived_nonstreaming_apps){
          if(anomaly_id == running_app->app_id){
            running_app->anomaly_or_not = true;
          }
        }
      }
    }

  if (arrived_nonstreaming_apps.size() != 0){
    //#for (auto iterator = arrived_nonstreaming_apps.begin(); iterator != arrived_nonstreaming_apps.end(); iterator++){
    for (int iter = 0; iter < arrived_nonstreaming_apps.size();){
      auto front = arrived_nonstreaming_apps.begin();
      std::advance(front, iter);
      auto running_app = *front;
      if(running_app->anomaly_or_not){
        bool kill = true;
        for (int i = 0; i < cedr_config.getTotalResources(); i++) {
          if(hardware_thread_handle[i].task != nullptr){
            pthread_mutex_lock(&(hardware_thread_handle[i].resource_mutex));
            auto app = hardware_thread_handle[i].task->app_pnt;
            if(hardware_thread_handle[i].task->app_pnt->app_id == running_app->app_id){
              kill = false;
            }
            pthread_mutex_unlock(&(hardware_thread_handle[i].resource_mutex));
          }
        }
        if(kill){
          printf("APP is anomaly, killing %s with id:%d\n", running_app->app_name, running_app->app_id);
          pthread_cancel(running_app->app_pthread);
          pthread_join(running_app->app_pthread, NULL);
          arrived_nonstreaming_apps.remove(running_app);
          completed_nonstreaming_apps.push_back(running_app);
          #if defined(USEPERF)
          if (cedr_config.getUsePERF()){
            unsigned long long perf_counter[PERF_EVENT_NUM];
            for (int i=0; i < PERF_EVENT_NUM; i++){
              ioctl(running_app->perf_fd[i], PERF_EVENT_IOC_DISABLE, 0);
            }
            for (int i=0; i < PERF_EVENT_NUM; i++){
              perf_counter[i] = readPerfCounter(running_app->perf_fd[i]);
              running_app->APP_perf_counters[i] = perf_counter[i];
              close(running_app->perf_fd[i]);
            }
          }
          #endif          
        }else{
          iter++;
        }
      }else{
        iter++;
        continue;
      }
    }
  }
  #endif 
  }
   

  for (int i = 0; i < cedr_config.getTotalResources(); i++) {
    if(hardware_thread_handle[i].is_sleeping == true)
    {
      pthread_cond_signal(&(hardware_thread_handle[i].resource_cond));
      hardware_thread_handle[i].is_sleeping = false;
    }
    pthread_join(resource_handle[i], nullptr);
  }

  LOG_INFO << "Terminated threads";
  sleep_time.tv_sec = 0;
  sleep_time.tv_nsec = 10000000;
  nanosleep(&sleep_time, nullptr);  
  
#if defined(ENABLE_IL_ORACLE_LOGGING)
  ////////////////////////////////////
  // IL-Sched
  ////////////////////////////////////
  // Write out all the tasks (features and labels) to file
  ////////////////////////////////////
  if (cedr_config.getScheduler().compare("EFT") == 0 || cedr_config.getScheduler().compare("ETF") == 0) {
    std::list<struct_ILOracle_task> task_list;
    struct_ILOracle_task task_info;
    task_list = cedr_config.getILOracleTaskList();
    // task_it   = task_list.begin();

    std::list<struct_ILOracle_task>::iterator task_it;
    std::list<struct_ILOracle_PE>::iterator pe_it;

    // Check if trace file creation results in errors
    FILE *il_oracle_fp;
    il_oracle_fp = fopen((log_path + "/il_oracle.log").c_str(), "w");

    if (il_oracle_fp == nullptr){
      LOG_ERROR << "Error outputting IL Oracle file!";
    } else {
      // Iterate over all tasks in Oracle
      for (task_it = task_list.begin(); task_it != task_list.end(); ++task_it) {

        // Iterate over all PEs for each task
        for (pe_it = (*task_it).PEInfo.begin(); pe_it != (*task_it).PEInfo.end(); ++pe_it) {
            fprintf(il_oracle_fp, "%d,%" PRId64 ",", (*pe_it).isSupported, (*pe_it).finish_time);
        }
        fprintf(il_oracle_fp, "%d\n", (*task_it).resource_index);
      }

      // Close file handles and change permissions
      fclose(il_oracle_fp);
      chmod((log_path + "/il_oracle.csv").c_str(), S_IRWXU | S_IRWXG | S_IROTH | S_IXOTH);
    }
  }
  ////////////////////////////////////  

#else
  if(cedr_config.getLogTraces()){

  // Log tasks from the completed task queues and free them
  unsigned int total_resource_count = cedr_config.getTotalResources();
  for (unsigned int i = 0; i < total_resource_count; i++) {
    completed_task_queue_length = hardware_thread_handle[i].completed_task_dequeue.size();
    while (completed_task_queue_length != 0) {
      task_nodes *task = hardware_thread_handle[i].completed_task_dequeue.front();
      hardware_thread_handle[i].completed_task_dequeue.pop_front();

      struct struct_logging log_obj {};
      strcpy(log_obj.app_name, task->app_pnt->app_name);
      log_obj.task_id = task->task_id;
      log_obj.app_id = task->app_pnt->app_id;
      strcpy(log_obj.task_name, task->task_name.c_str());
      strcpy(log_obj.assign_resource_name, task->assigned_resource_name.c_str());
      log_obj.start = task->start;
      log_obj.end = task->end;
      stream_timing_log.push_back(log_obj);
      delete task;

      completed_task_queue_length--;
    }
  }
  #if defined(TASK_LOGGING) // timing_trace.log and  schedule_trace.csv can be very large! we do not need it for anomaly detection. 
  {
    // Sort the stream timing log based on start time of tasks
    // This resolves edge cases where tasks are pushed into the stream_timing_log in the "wrong" order because of
    // the order in which CEDR checks for completed applications across all PEs   
    stream_timing_log.sort([](struct struct_logging first, struct struct_logging second) {
      return (first.start) < (second.start);
    });

    std::list<struct struct_logging>::iterator it;
    it = stream_timing_log.begin();
    if(cedr_config.getPeriodicLogs() == false){
      trace_fp = fopen((log_path + "/timing_trace.log").c_str(), "w");
    }
    if (trace_fp == nullptr) {
      LOG_ERROR << "Error opening output trace file!";
    } else {
      while (it != stream_timing_log.end()) {

        struct struct_logging task = *it;
        uint64_t s0, e0;  
        s0 = (task.start);
        e0 = (task.end);      

        if (e0 > latestFinish) {
          latestFinish = e0;
        }
        if (s0 < earliestStart) {
          earliestStart = s0;
        }

        fprintf(trace_fp,
                "app_id: %d, app_name: %s, task_id: %d, task_name: %s, "
                "resource_name: %s, ref_start_time: %" PRIu64 ", ref_stop_time: %" PRIu64 ", "
                "actual_exe_time: %" PRIu64 "\n",
                task.app_id, task.app_name, task.task_id, task.task_name, task.assign_resource_name, s0, e0, e0 - s0);

	it = stream_timing_log.erase(it);
      }
      fclose(trace_fp);
      chmod((log_path + "/timing_trace.log").c_str(), S_IRWXU | S_IRWXG | S_IROTH | S_IXOTH);
    }
  }


  // Schedule log capturing
  {
    std::list<struct struct_schedlogging>::iterator it;
    it = sched_log.begin();

    if(cedr_config.getPeriodicLogs() == false){
      schedtrace_fp = fopen((log_path + "/schedule_trace.log").c_str(), "w");
    }
    if (schedtrace_fp == nullptr){
      LOG_ERROR << "Error outputting schedule trace file!";
    }
    else{
      while (it != sched_log.end()){
        struct struct_schedlogging schedlog_element = *it;

        uint64_t s1 = schedlog_element.start;
        uint64_t e1 = schedlog_element.end;

        fprintf(schedtrace_fp, "ready_queue_size: %u, ref_start_time: %" PRIu64 ", ref_stop_time: %" PRIu64 ", sheduling_overhead: %" PRIu64 " ns\n",
                schedlog_element.ready_queue_size, s1, e1, e1-s1);
        total_sched_overhead += (e1-s1);
        total_ready_tasks += schedlog_element.ready_queue_size;
        it = sched_log.erase(it);
      }
      fprintf(schedtrace_fp, "total_ready_tasks: %u, total_scheduling_overhead: %" PRIu64 " ns\n",
              total_ready_tasks, total_sched_overhead);
      fclose(schedtrace_fp);
      chmod((log_path + "/schedule_trace.log").c_str(), S_IRWXU | S_IRWXG | S_IROTH | S_IXOTH);
    }
  }
  #endif 
  // Log completed applications from completed_nonstreaming_app list and free them
  for (auto completed_app = completed_nonstreaming_apps.begin(), completed_app_end = completed_nonstreaming_apps.end(); completed_app!=completed_app_end;) {
    struct struct_applogging applog_obj {};
    auto erase_app = (*completed_app); completed_app++;
    strncpy(applog_obj.app_name, erase_app->app_name, 50);
    applog_obj.app_id = erase_app->app_id;
    applog_obj.arrival = erase_app->arrival_time;
    applog_obj.start = erase_app->start_time;
    applog_obj.end = erase_app->finish_time; 
    applog_obj.app_runtime = applog_obj.end - applog_obj.start;
    applog_obj.app_lifetime = applog_obj.end - applog_obj.arrival;
#if defined(ANOMALY_DETECTION)
    total_makespan_start = applog_obj.start > total_makespan_start ? total_makespan_start : applog_obj.start;
    total_makespan_end = applog_obj.end > total_makespan_end ? applog_obj.end : total_makespan_end;
    struct struct_adfeaturelogging featurelog_obj {};
    strncpy(featurelog_obj.app_name, applog_obj.app_name, 50);
    featurelog_obj.app_id = applog_obj.app_id;
    featurelog_obj.arrival = applog_obj.arrival;
    featurelog_obj.start = applog_obj.start;
    featurelog_obj.end = applog_obj.end;
    featurelog_obj.app_runtime = applog_obj.app_runtime;
    featurelog_obj.app_lifetime = applog_obj.app_lifetime;
    featurelog_obj.task_count = erase_app->task_count;
    featurelog_obj.max_in_ready_queue = erase_app->max_in_ready_queue;
    featurelog_obj.max_in_todo_queue = erase_app->max_in_todo_queue;
    featurelog_obj.PE_todo_queue = (unsigned int *)calloc(cedr_config.getTotalResources(), sizeof(unsigned int));
    for (int i = 0; i < cedr_config.getTotalResources(); i++){
      featurelog_obj.PE_todo_queue[i] = erase_app->PE_todo_queue[i];
    }
    featurelog_obj.file_size = erase_app->file_size;
    featurelog_obj.min_task = erase_app->total_task == 0 ? 0 : erase_app->min_task; //erase_app->min_task;
    featurelog_obj.max_task = erase_app->total_task == 0 ? 0 : erase_app->max_task; //erase_app->max_task;
    featurelog_obj.mean_task = erase_app->total_task == 0 ? 0.0f : (float) erase_app->total_task / (float) erase_app->task_count; //(float) erase_app->total_task / (float) erase_app->task_count;
    #if defined(USEPERF)
    if (cedr_config.getUsePERF()){
      unsigned long long perf_counter[PERF_EVENT_NUM];
      /*for (int i=0; i < PERF_EVENT_NUM; i++){
        ioctl(erase_app->perf_fd[i], PERF_EVENT_IOC_DISABLE, 0);
      }*/
      for (int i=0; i < PERF_EVENT_NUM; i++){
        perf_counter[i] = erase_app->perf_fd[i] < 0 ? erase_app->APP_perf_counters[i] : readPerfCounter(erase_app->perf_fd[i]);
        erase_app->APP_perf_counters[i] = perf_counter[i];
        featurelog_obj.API_perf_counters[i] = erase_app->API_perf_counters[i];
        featurelog_obj.APP_perf_counters[i] = erase_app->APP_perf_counters[i];
        //close(erase_app->perf_fd[i]);
          erase_app->perf_fd[i] = -1;
      }
    }
    #endif   
    #if defined(CUPTI_LOGGING)
      for (int i=0; i < CUPTI_EVENT_NUM; i++){
        featurelog_obj.APP_cupti_counters[i] = erase_app->APP_cupti_counters[i];
      }
    #endif
    ad_feature_log.push_back(featurelog_obj);
#endif
    app_log.push_back(applog_obj);

    completed_nonstreaming_apps.remove(erase_app);
    free(erase_app);
  }

  // App Runtime log capturing
  // TODO: Add sorting of application logs by earliest to latest time, similar to task logging
  {
    std::list<struct struct_applogging>::iterator it;
    it = app_log.begin();

    if(cedr_config.getPeriodicLogs() == false){
      apptrace_fp = fopen((log_path + "/appruntime_trace.log").c_str(), "w");
    }
    if (apptrace_fp == nullptr){
      LOG_ERROR << "Error outputting schedule trace file!";
    }
    else{
      while (it != app_log.end()){
        struct struct_applogging applog_element = *it;

        fprintf(apptrace_fp, "app_id: %d, app_name: %s, ref_arrival_time: %" PRIu64 ", ref_start_time: %" PRIu64 ", ref_end_time: %" PRIu64 ", app_runtime: %" PRIu64 ", app_lifetime: %" PRIu64 " \n",
                applog_element.app_id, applog_element.app_name, applog_element.arrival, applog_element.start, applog_element.end, applog_element.app_runtime, applog_element.app_lifetime);
        it = app_log.erase(it);
      }
      fclose(apptrace_fp);
      chmod((log_path + "/appruntime_trace.log").c_str(), S_IRWXU | S_IRWXG | S_IROTH | S_IXOTH);
    }
  }
  }
//#if defined(ANOMALY_DETECTION)
//  fclose(ad_features_fp);
//#endif
/*#if defined(ANOMALY_DETECTION)
    if(!cedr_config.getPeriodicLogs()){
      ad_features_fp = fopen((log_path + "/ad_features.csv").c_str(), "w");
      if(ad_features_fp == nullptr){
        LOG_ERROR << "Error outputting anomaly detection feature file!";
      }
      fprintf(ad_features_fp, "app_id,app_name,app_size,app_runtime,app_task_count,max_in_ready_queue,max_in_todo_queue,ref_arrival_time,app_diff_arrival_time,app_lifetime,app_api_min,app_api_max,app_api_mean");
      for (int i = 0; i < cedr_config.getTotalResources(); i++) {
       fprintf(ad_features_fp, ",%s_todo_queue", hardware_thread_handle[i].resource_name.c_str());
      }
      for (int i = 0; i < cedr_config.getTotalResources(); i++) {
       fprintf(ad_features_fp, ",%s", hardware_thread_handle[i].resource_name.c_str());
      }
      fprintf(ad_features_fp, "\n");
    }
    std::list<struct struct_adfeaturelogging>::iterator it;
    it = ad_feature_log.begin();
    uint64_t diff_arrival_time=0;
    uint64_t prev_arrival_time=it->arrival;
    while(it != ad_feature_log.end()){
      struct struct_adfeaturelogging featurelog_obj = *it;
      diff_arrival_time = (featurelog_obj.arrival > prev_arrival_time) ? featurelog_obj.arrival - prev_arrival_time : prev_arrival_time - featurelog_obj.arrival;
      prev_arrival_time = featurelog_obj.arrival;
      fprintf(ad_features_fp, "%d,%s,%llu,%" PRIu64 ",%u,%u,%u,%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%f",
                               featurelog_obj.app_id, featurelog_obj.app_name, featurelog_obj.file_size, featurelog_obj.app_runtime, featurelog_obj.task_count, featurelog_obj.max_in_ready_queue, featurelog_obj.max_in_todo_queue, featurelog_obj.arrival, diff_arrival_time, featurelog_obj.app_lifetime, featurelog_obj.min_task, featurelog_obj.max_task, featurelog_obj.mean_task);
      for (int i = 0; i < cedr_config.getTotalResources(); i++){
        fprintf(ad_features_fp, ",%u", featurelog_obj.PE_todo_queue[i]);
      }
      for (int i = 0; i < cedr_config.getTotalResources(); i++){
        fprintf(ad_features_fp, ",%f", hardware_thread_handle[i].total_runtime / (float) (total_makespan_end - total_makespan_start) );
      }
      fprintf(ad_features_fp, "\n");
      it = ad_feature_log.erase(it);
    }
    fclose(ad_features_fp);
    chmod((log_path + "/ad_features.csv").c_str(), S_IRWXU | S_IRWXG | S_IROTH | S_IXOTH);
#endif // ANOMALY_DETECTION endif*/

#endif

  free(ipc_cmd.message);
  closeAPIImplementations();
  LOG_INFO << "Run logs are available in : " << log_path;
  LOG_INFO << "The makespan of that log is: " << latestFinish - earliestStart << " ns (" << (latestFinish - earliestStart) / 1000 << " us)";
}
