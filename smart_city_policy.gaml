model smart_city_policy

global {

    int number_of_agents <- 50;
    string network_topology <- "Scale-Free";

    // ui parameters for topic selection
    string topic_selection <- "random from list";
    string custom_topic_input <- "custom topic";

    list<string> debate_topics;
    string api_url <- "http://127.0.0.1:8000";

    // active_moderator condition
    string simulation_condition <- "trolls" among: ["control", "trolls", "moderator", "active_moderator"];

    float moderator_share <- 0.15;

    // explicit graph structure and edge list
    list<pair> my_edges;
    graph social_network;

    int max_concurrent_thinking <- 2;
    int total_completed_interactions <- 0;

    string current_run_id <- "";

    // Guards the one-time /end_run call below. Without this, the backend
    // keeps this run's Chroma memory collection and interaction buffer in
    // RAM forever once the run finishes, because nothing ever told it the
    // run was done. Across a 400-run batch that memory never gets freed
    bool run_ended <- false;

    // Watchdog state. A run can wedge: if the backend loses the run (restart),
    // Ollama stops answering, or a task result is lost, the agents that are
    // "thinking" never get released. Once max_concurrent_thinking agents are
    // stuck like that no new interaction can start, the interaction counter
    // freezes below the target and GAMA spins forever (millions of cycles)
    // The watchdog measures REAL time without a new completed interaction
    float idle_seconds <- 0.0;   // real seconds without a new interaction, reported by the backend
    int poll_failures <- 0;
    int last_progress_count <- 0;
    int heal_attempts <- 0;
    bool stalled <- false;

    // Resumable batch. The backend counts finished runs per (condition, topic) cell.
    // If a cell already has `runs_per_cell_target` finished runs (or that many are in
    // progress) it answers "skipped" and this simulation ends immediately, so the same
    // batch can be relaunched after any crash and only does the missing work
    // Raise the target stepwise (5 -> 10 -> 15 -> 20) to keep every cell balanced
    // 0 disables skipping (GUI runs)
    int runs_per_cell_target <- 0;
    bool skip_run <- false;
    float stall_timeout_s <- 600.0;   // 10 minutes without any new interaction

    init {

        string safe_topic <- replace(topic_selection, " ", "_");
        string request_url <- api_url + "/init_run?topic=" + safe_topic + "&condition=" + simulation_condition + "&seed=" + string(seed) + "&target=" + string(runs_per_cell_target);

        skip_run <- false;
        try {
            map<string, unknown> init_response <- json_file(request_url).contents;
            if (string(init_response["status"]) = "skipped") {
                skip_run <- true;
                write "SKIP " + simulation_condition + " / " + topic_selection + " (cell already has enough runs)";
            } else {
                current_run_id <- string(init_response["run_id"]);
                write "python backend init: " + string(init_response["file"]) + " (run_id=" + current_run_id + ")";
            }
        } catch {
            // no backend = no data, End this simulation at once instead of running a whole
            // debate that logs nothing
            skip_run <- true;
            write "ERROR: backend unreachable at " + api_url + " - ending this simulation. Is uvicorn running?";
        }

        total_completed_interactions <- 0;
        run_ended <- false;
        stalled <- false;
        heal_attempts <- 0;
        last_progress_count <- 0;
        idle_seconds <- 0.0;
        poll_failures <- 0;

        // 5 urban policy topics
        if (topic_selection = "random from list") {
            debate_topics <- [
                "low-emission zones",
                "urban surveillance versus citizen privacy",
                "15-minute cities",
                "public transit versus private vehicle investment",
                "smart-grid dynamic pricing"
            ];
        } else if (topic_selection = "custom topic") {
            debate_topics <- [custom_topic_input];
        } else {
            debate_topics <- [topic_selection];
        }

        create citizen number: number_of_agents;

        // safe network initialization
        my_edges <- [];

        if (network_topology = "Scale-Free") {
            list<citizen> active_nodes <- [citizen[0], citizen[1]];
            my_edges <+ (citizen[0]::citizen[1]);

            loop i from: 2 to: length(citizen) - 1 {
                citizen new_node <- citizen[i];
                loop j from: 1 to: 2 {
                    if (length(active_nodes) > 0) {
                        citizen target <- one_of(active_nodes);
                        if (not (my_edges contains (new_node::target)) and not (my_edges contains (target::new_node))) {
                            my_edges <+ (new_node::target);
                            active_nodes <+ new_node;
                            active_nodes <+ target;
                        }
                    }
                }
            }
        } else if (network_topology = "Small Ecosystem") {
            ask citizen {
                list<citizen> close <- (citizen - self) at_distance 20.0;
                loop c over: close {
                    my_edges <+ (self::c);
                }
            }
        } else { // random
            ask citizen {
                loop i from: 1 to: 2 {
                    citizen target <- one_of(citizen - self);
                    my_edges <+ (self::target);
                }
            }
        }

        // create network
        social_network <- as_edge_graph(my_edges);

        //  role assignments including active_refuter
        int troll_count <- (simulation_condition = "control") ? 0 : int(number_of_agents * 0.15);
        int fact_checker_count <- (simulation_condition = "moderator") ? int(number_of_agents * moderator_share) : 0;
        int active_refuter_count <- (simulation_condition = "active_moderator") ? int(number_of_agents * moderator_share) : 0;

        ask troll_count among citizen { role <- "troll"; }
        ask fact_checker_count among (citizen where (each.role = "citizen")) { role <- "fact_checker"; }
        ask active_refuter_count among (citizen where (each.role = "citizen")) { role <- "active_refuter"; }

        // multi topic opinion initialization
        ask citizen {
            loop topic over: debate_topics {
                if (role = "troll") {
                    opinions[topic] <- flip(0.5) ? 0.0 : 1.0;
                }
                else {
                    opinions[topic] <- rnd(1.0);
                }
            }
       }
   }

    reflex poll_completion_count when: (cycle mod 100 = 0) and (current_run_id != "") {
        try {
            map<string, unknown> response <- json_file(api_url + "/interaction_count?run_id=" + current_run_id).contents;
            total_completed_interactions <- int(response["count"]);
            idle_seconds <- float(response["idle_seconds"]);
            poll_failures <- 0;
        } catch {
            poll_failures <- poll_failures + 1;
            if (poll_failures > 50 and not run_ended) {
                write "WATCHDOG: backend not answering for run_id=" + current_run_id + ". Ending this simulation.";
                stalled <- true;
                run_ended <- true;
            }
        }
    }

    // Fires exactly once per run, the first cycle the target is reached.
    // Tells the backend this run is finished so it can drop the run's
    // Chroma collection and interaction buffer from memory. This is what
    // actually keeps a long batch (e.g. 400 runs) from slowly eating all
    // available RAM and crashing partway through
    reflex end_run_on_completion when: (total_completed_interactions >= 500) and not run_ended and (current_run_id != "") {
        run_ended <- true;
        try {
            map<string, unknown> response <- json_file(api_url + "/end_run?run_id=" + current_run_id).contents;
            write "Target reached (" + string(total_completed_interactions) + " interactions). Backend run state freed, run_id=" + current_run_id;
        } catch {
            write "warning: could not reach /end_run for run_id=" + current_run_id + " - backend memory for this run was not freed.";
        }
    }

    // Stall watchdog (checked every 500 cycles)
    reflex watchdog when: (cycle mod 500 = 0) and (current_run_id != "") and (not run_ended) and (not stalled) {
        if (idle_seconds > stall_timeout_s) {
            if (heal_attempts < 1) {
                heal_attempts <- heal_attempts + 1;
                write "WATCHDOG: no new interaction for 10 min at " + string(total_completed_interactions) + "/500 (run_id=" + current_run_id + "). Releasing stuck agents.";
                ask citizen {
                    is_thinking <- false;
                    current_task_id <- "";
                    current_partner <- nil;
                }
                idle_seconds <- 0.0;
                try {
                    map<string, unknown> r0 <- json_file(api_url + "/interaction_count?run_id=" + current_run_id + "&reset=1").contents;
                } catch { }
            } else {
                write "WATCHDOG: run STALLED at " + string(total_completed_interactions) + "/500 (run_id=" + current_run_id + "). Ending it so the batch can continue.";
                stalled <- true;
                run_ended <- true;
                try {
                    map<string, unknown> r <- json_file(api_url + "/end_run?run_id=" + current_run_id).contents;
                } catch { }
            }
        } else if (total_completed_interactions > last_progress_count) {
            last_progress_count <- total_completed_interactions;
            heal_attempts <- 0;
        }
    }
}


species citizen {
    int agent_id <- rnd(1000, 9999);
    string role <- "citizen";

    map<string, float> opinions;
    float avg_opinion -> empty(opinions) ? 0.5 : mean(opinions.values);

    bool is_thinking <- false;
    string current_task_id <- "";
    string last_statement <- "i am ready to talk.";
    string active_topic <- "";
    citizen current_partner <- nil;

    rgb current_color -> rgb(int(avg_opinion * 255), 0, int((1 - avg_opinion) * 255));

    aspect base {
        if (role = "troll") {
            draw square(3.0) color: current_color border: #brown;
            draw "TROLL" at: {location.x - 2, location.y + 3.5} color: #brown font: font("Helvetica", 10, #bold);
        } else if (role = "influencer") {
            draw hexagon(3.5) color: current_color border: #gold;
            draw "INFL" at: {location.x - 2, location.y + 3.5} color: #gold font: font("Helvetica", 10, #bold);
        } else if (role = "skeptic") {
            draw triangle(3.0) color: current_color border: #darkblue;
        } else if (role = "fact_checker") {
            draw cross(3.5, 1.0) color: current_color border: #darkgreen;
            draw "MOD" at: {location.x - 2, location.y + 3.5} color: #darkgreen font: font("Helvetica", 10, #bold);
        } else if (role = "active_refuter") {
            draw rectangle(3.5,5.5) color: current_color border: #darkblue;
            draw "ACT_MOD" at: {location.x - 2, location.y + 3.5} color: #darkblue font: font("Helvetica", 10, #bold);
        } else {
            draw circle(1.8) color: current_color border: #black;
        }

        draw string(avg_opinion with_precision 2) at: {location.x - 1, location.y + 2} color: #black font: font("Helvetica", 10, #bold);

        string display_text <- is_thinking ? "thinking..." : last_statement;
        draw display_text at: {location.x - 3, location.y - 2} color: #black font: font("Helvetica", 12, #bold);
    }

    reflex find_partner when: (not is_thinking) and flip(0.02) and (citizen count (each.is_thinking) < max_concurrent_thinking) and (current_run_id != "") {
        if (social_network != nil) {
            list<citizen> neighbors <- social_network neighbors_of self;

            if (length(neighbors) > 0) {
                current_partner <- one_of(neighbors);
                active_topic <- one_of(debate_topics);

                string safe_topic <- replace(active_topic, " ", "%20");
                float current_score <- opinions[active_topic];

                string request_url <- api_url + "/interact?agent_id=" + string(agent_id) +
                                      "&current_opinion=" + string(current_score) +
                                      "&partner_id=" + string(current_partner.agent_id) +
                                      "&role=" + role +
                                      "&topic=" + safe_topic +
                                      "&run_id=" + current_run_id;

                try {
                    map<string, unknown> response <- json_file(request_url).contents;
                    if (response["task_id"] != nil) {
                        current_task_id <- string(response["task_id"]);
                        is_thinking <- true;
                    }
                } catch {}
            }
        }
    }

    reflex check_llm_response when: is_thinking and current_task_id != "" and (cycle mod 50 = 0) {
        string request_url <- api_url + "/status/" + current_run_id + "/" + current_task_id;

        try {
            map<string, unknown> response <- json_file(request_url).contents;
            string task_status <- string(response["status"]);

            if (task_status = "completed") {
                float new_score <- float(response["new_opinion"]);
                opinions[active_topic] <- new_score;
                last_statement <- string(response["reply"]);

                if (current_partner != nil and social_network != nil) {
                    float partner_score <- current_partner.opinions[active_topic];
                    float diff <- abs(new_score - partner_score);

                    if (diff > 0.6 and flip(0.3)) {
                        remove (self::current_partner) from: my_edges;
                        remove (current_partner::self) from: my_edges;

                        list<citizen> available <- list(citizen) - (social_network neighbors_of self) - self;
                        if (length(available) > 0) {
                            citizen new_friend <- one_of(available);
                            my_edges <+ (self::new_friend);
                        }

                        social_network <- as_edge_graph(my_edges);
                        last_statement <- "unfollowed! too much disagreement.";
                    }
                }

                is_thinking <- false;
                current_task_id <- "";
                current_partner <- nil;
            } else if (task_status = "error") {
                last_statement <- "...(connection error)";
                is_thinking <- false;
                current_task_id <- "";
                current_partner <- nil;
            }
        } catch {}
    }
}

experiment RunSim type: gui {
    parameter "Number of Agents:" var: number_of_agents category: "Simulation Settings" min: 10 max: 100;
    parameter "Max Concurrent Interactions:" var: max_concurrent_thinking category: "Simulation Settings" min: 1 max: 20;
    parameter "Network Topology:" var: network_topology category: "Network Settings" among: ["Random", "Small Ecosystem", "Scale-Free"];
    parameter "Debate Topic Mode:" var: topic_selection category: "Context Settings" among: [
        "random from list",
        "low-emission zones",
        "urban surveillance versus citizen privacy",
        "15-minute cities",
        "public transit versus private vehicle investment",
        "smart-grid dynamic pricing",
        "custom topic"
    ];
    parameter "Manual Custom Topic:" var: custom_topic_input category: "Context Settings";

    output {
        layout #split;
        display Map type: opengl background: #white {
            graphics "edges" {
                if (social_network != nil) {
                    loop e over: social_network.edges {
                        draw geometry(e) color: #lightgray;
                    }
                }
            }
            species citizen aspect: base;
        }

        display Average_Polarization type: java2D {
            chart "Society Average Opinion Distribution" type: histogram background: #black color: #white axes: #white {
                data "Extreme 0.0" value: citizen count (each.avg_opinion < 0.2) color: #blue;
                data "Moderate 0.0" value: citizen count (each.avg_opinion >= 0.2 and each.avg_opinion < 0.4) color: #cornflowerblue;
                data "Neutral (0.5)" value: citizen count (each.avg_opinion >= 0.4 and each.avg_opinion < 0.6) color: #purple;
                data "Moderate 1.0" value: citizen count (each.avg_opinion >= 0.6 and each.avg_opinion < 0.8) color: #indianred;
                data "Extreme 1.0" value: citizen count (each.avg_opinion >= 0.8) color: #red;
            }
        }
    }
}

// finished runs is skipped in a few seconds, so relaunching after a crash only does the missing work
experiment RobustnessCheck type: batch repeat: 20 keep_seed: false
    until: (total_completed_interactions >= 500) or stalled or skip_run {

    parameter "Runs per cell target:" var: runs_per_cell_target <- 10;
    parameter "Number of Agents:" var: number_of_agents <- 50;
    parameter "Max Concurrent Interactions:" var: max_concurrent_thinking <- 2;
    parameter "Network Topology:" var: network_topology <- "Scale-Free";
    parameter "Moderator Share:" var: moderator_share <- 0.15;

    parameter "Simulation Condition:" var: simulation_condition among: ["control", "trolls", "moderator", "active_moderator"];
    parameter "Debate Topic Mode:" var: topic_selection among: [
        "low-emission zones",
        "urban surveillance versus citizen privacy",
        "15-minute cities",
        "public transit versus private vehicle investment",
        "smart-grid dynamic pricing"
    ];
}
